"""
Server settings: what an operator configures for M5's controls and lists.
=========================================================================
`docs/working/PLAN_TEST_RESULTS.md` §6 ("M5's boundaries"), D7, D8 and §4.9
question 3; SPEC_4 §3 (deployment mode M1); UI-06 (the owner's decision of
2026-11-16). Each reader returns a `Setting`: the value in effect and where it
came from (`source`), or why the feature that needs it is off.

**Where a setting comes from** (since 2026-11-16; one resolution for every
reader, `_resolve`, read at each use and never from a request):

1. an environment variable of the process that is set and not empty: source
   ``environment``, a start-time override, which always wins;
2. else the **applied** value of the saved settings file
   (`src/config/deployment_settings.py`: chosen in Settings › Data locations,
   kept outside the repository and read again at the next start): source
   ``saved``;
3. else, for the deployment mode only, the local start's default (below):
   source ``local-default``;
4. else nothing: the feature is off with a stated reason, never a default path.

So the service, a command run by hand by the same account and a job the
service starts read the same values, from the same file, with no environment
prepared first; nothing writes a resolved value into an environment, so a
restart reads the file again. *History: from M5-1 until 2026-11-16 these
settings came only from the environment ("no route, form or saved UI file can
set one"). The owner withdrew that rule on 2026-11-16 because it made a start
by double click unusable; an environment-configured deployment keeps working
unchanged, since an explicit variable still wins.*

Every data location is shown in one view -- in effect, its source, the saved
value, pending or not, its problem -- by Settings › Data locations,
``GET /api/v1/settings/deployment`` and ``scripts/deployment_settings.py
show`` (`src/utils/deployment_view.py`), which read through the readers here
and `configured` (this read point's raw answer), never a reader of their own.

| Variable | Saved as | What it is | Unset |
|---|---|---|---|
| `SHEPHERD_DEPLOYMENT_MODE` | not saved | SPEC_4's deployment mode; only the exact value `M1` enables operator controls, which D8's check then allows request by request (below). Unset, the local start's default applies | read-only |
| `SHEPHERD_WORKSPACES_ROOT` | `workspaces_root` | the one workspace root: its subdirectories are the workspaces the server lists (SPEC_4 M1's "one explicit workspace namespace"), and the GPU lock is `.shepherd-gpu.lock` directly under it | no workspace listed; no GPU lock, so every managed GPU job is refused |
| `SHEPHERD_REGISTRY` | `registry` | the cohort registry (the `--registry` of the CLI), the only one reports are registered from and cohort versions measured in (`deployment_registry_refusal`) | no cohort feature; every registration and `--cohort` measurement refused |
| `SHEPHERD_INTAKE_DIR` | `intake_dir` | where an operator places import sources | no import source |
| `SHEPHERD_SOURCES_DIR` | `sources_dir` | the source files folder: the ontology and annotation files Datasets downloads or adds, kept once by content (`src.kg.source_store`); outside the repository and kept apart from the workspaces folder and the registry (`KEPT_APART`), and since 2026-12-01 from the transfer folder | nothing can be downloaded, added or built in Datasets |
| `SHEPHERD_TRANSFER_DIR` | `transfer_dir` | the transfer folder (optional; the package round, 2026-12-01): where Datasets writes a package of a workspace and its models for another server and reads one brought from one, usually the folder a USB drive is mounted at; outside the repository and kept apart from the workspaces, source files and import folders and the registry (`KEPT_APART`). Nothing there now (a drive unplugged) is a state of its own, `Setting.missing` | no package can be exported or imported |
| `SHEPHERD_TRAINING_EVIDENCE_DIRS` | `training_evidence_dirs` (a list) | R10 evidence directories, `os.pathsep`-separated in the environment (optional); one that cannot be checked is kept and noted | none |

**A saved value is checked like an environment value**, by the same
functions at each read (`check_operator_directory`, `check_registry_root`,
`is_directory`), and a value to be saved is checked by them before it is
(`check_data_location`). A saved settings file that cannot be read is a
problem for every setting that would come from it, naming the file; it is
never read as empty. *Since BACKLOG 120 (2026-12-19):* a read of it the system
refused says the class's next step for the administrator (too many open files,
permission denied, another cause: `deployment_settings.SavedFile.next_step`),
never Settings, and carries the class (`Setting.refused_by_system`); its next
read tries again.

**The GPU lock's location is read here too** (`gpu_lock_location`, the one
rule `src.utils.gpu_lock` applies). **The workspaces root is its one name**:
the lock is `.shepherd-gpu.lock` under the workspaces root in effect, and no
other setting names one (root-cause round, P24-S1 and its verification). With
no root, every managed GPU job is refused (review of 8242b47, P2-4). A saved
root changes only when nothing could be using the old lock, and never while
the applying service's own start-up setting names another root
(`src/utils/settings_store.py`, `apply_saved`).

**A missing setting turns its feature off with a stated reason; nothing falls
back to a default path**, inside the repository or anywhere else. The
repository's `data/workspaces/` is a workspace root only when the operator names
it. The reasons point to Settings › Data locations in plain words; the
variable follows as "Ref:" for a start from the command line (UI-06, item 9).

**One rule for a directory an operator names** (`check_operator_directory`):
absolute, resolved, an existing directory, and for the two that hold
patient-level data (the registry and the intake directory) and the source
files folder and the transfer folder outside the repository after `resolve()`,
so a symlink into the tree is caught. The source files folder is also kept
apart from the workspaces folder and the registry (`KEPT_APART`, 2026-11-29),
and the transfer folder from those three and the import folder (2026-12-01).
**A transfer folder with nothing at its path** (a drive unplugged from a
desktop automount) is refused as every folder that is not there is, by the
`DirectoryMissing` refusal, and its reader says so as a state of its own
(`Setting.missing`) in neutral words (`TRANSFER_DIR_NOT_THERE`, its problem;
the pages' notice and row), never a refusal's. The registry
rule is `check_registry_root`, and `src.evaluation.cohort_registry.
validate_registry` applies the same function, so `--registry` on the command line
and the service's registry are one rule. It lives here, below
`src.evaluation`, because the D8 check and the GPU lock in `src.utils` read these
settings too.

**Whether a named path is a directory is one explicit stat** (`is_directory`):
it is one; it is not and cannot be one (absent, not a directory, a link loop, a
name too long to exist, a path that cannot be encoded); or its state cannot be
learned (a parent the account may not enter, an I/O error), which is neither.
`check_operator_directory` refuses the last as `DirectoryUncheckable`, a
`DirectoryRefused`, so a required directory is refused for it as before. Only
the optional evidence setting keeps such an entry (`training_evidence_dirs`),
and R10 applies the same `is_directory` to `--training-evidence`, so the Test
page and the command line read a directory alike.

**The deployment mode** is never saved. An explicit `SHEPHERD_DEPLOYMENT_MODE`
is read as before: exactly `M1` enables, anything else is read-only and never
upgraded. Unset, **the local start's default** gives `M1` (source
``local-default``) only when `SHEPHERD_LOCAL_ENTRY` is exactly ``1`` and the
host passed to startup (`SHEPHERD_BIND_HOST`) is a loopback bind: the desktop
entry and `launch_shepherd.sh` start the launcher with ``--local-entry``, and
the launcher sets that variable only for a loopback bind (it is the
launcher's, like `SHEPHERD_BIND_HOST`). A uvicorn started by hand passes no
bind host and is not the local start.

**What the deployment mode does not do.** `M1` is one of D8's conditions, not an
authorisation: the check on each operator control (loopback arrival, no
forwarding header, a loopback Host) is D8's, applied where the request is
handled, for the local default as for an explicit `M1`; no route skips it.
Setting `M1` behind a reverse proxy or on a shared machine does not make
those controls safe (SPEC_4 §3: loopback is not authorisation).

**Where it is applied.** `deployment_mode()` is read by D8's check
(`src/utils/operator_access.py`) on every operator control, at the moment the
request is handled: without `M1`, every control is refused and the deployment
is read-only, whatever arrives on loopback.

**The network bind** (SPEC_4 §3.1, B1): the service binds `127.0.0.1` by
default, and a bind to any other address is refused unless
`SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1` (`network_bind`). The flag
records **risk acceptance, not a control**: it authenticates nobody, and it
never lifts D8's checks, so an operator control stays refused for every request
that does not arrive on loopback. It is read from the environment only, never
from the saved file. §3.1's three enforcement points apply that one
rule: the launcher and `src.api.main:main()` before they start anything, and
application startup (`startup_bind`) on the host those two pass in as
`SHEPHERD_BIND_HOST`, which they set to the address they bind every time (it is
theirs, not an operator's setting). A server handed a listening socket (uvicorn
``--fd``) has an address nothing here reads, so it counts as a network bind
(`inherited_socket_bind`).

Platform: nothing here is POSIX-only; `os.pathsep` is `;` on Windows.

Module: src/config/server_settings.py
"""
from __future__ import annotations

import errno
import ipaddress
import logging
import os
import stat
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, NamedTuple, Optional, Tuple

from src.config import deployment_settings, system_refusals
from src.config.deployment_settings import (
    KEY_INTAKE_DIR,
    KEY_REGISTRY,
    KEY_SOURCES_DIR,
    KEY_TRAINING_EVIDENCE_DIRS,
    KEY_TRANSFER_DIR,
    KEY_WORKSPACES_ROOT,
    PATH_KEYS,
)
from src.config.system_refusals import OPEN_FILES, OTHER_CAUSE, PERMISSION

logger = logging.getLogger(__name__)

#: The repository this module is part of. Computed from this file, as
#: `src/config/runtime_presets.py` does, and compared after `resolve()`.
REPO_ROOT = Path(__file__).resolve().parents[2]

ENV_DEPLOYMENT_MODE = "SHEPHERD_DEPLOYMENT_MODE"
ENV_WORKSPACES_ROOT = "SHEPHERD_WORKSPACES_ROOT"
ENV_REGISTRY = "SHEPHERD_REGISTRY"
ENV_INTAKE_DIR = "SHEPHERD_INTAKE_DIR"
ENV_SOURCES_DIR = "SHEPHERD_SOURCES_DIR"
ENV_TRANSFER_DIR = "SHEPHERD_TRANSFER_DIR"
ENV_TRAINING_EVIDENCE_DIRS = "SHEPHERD_TRAINING_EVIDENCE_DIRS"
#: The launcher's mark of the local start (`deployment_mode`): set by it, to
#: `LOCAL_ENTRY`, only for ``--local-entry`` and a loopback bind; an operator
#: does not set it.
ENV_LOCAL_ENTRY = "SHEPHERD_LOCAL_ENTRY"
LOCAL_ENTRY = "1"

#: Where a setting in effect came from (`Setting.source`): an environment
#: variable of the process (a start-time override), the saved settings file's
#: applied values, or the local start's default mode. None: nothing is set.
SOURCE_ENVIRONMENT = "environment"
SOURCE_SAVED = "saved"
SOURCE_LOCAL_DEFAULT = "local-default"
#: Where a clinician chooses a data location, as the reasons name it.
DATA_LOCATIONS = "Settings › Data locations"
#: The GPU lock's file name directly under the workspaces root, its one place
#: (`gpu_lock_location`).
GPU_LOCK_FILE_NAME = ".shepherd-gpu.lock"
ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND = "SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND"
#: The bind address the launcher and `src.api.main:main()` pass to application
#: startup (`startup_bind`). They set it to the host they bind, every time, and
#: remove it when they bind no host; an operator does not set it.
ENV_BIND_HOST = "SHEPHERD_BIND_HOST"

#: The address the service binds unless another is configured (SPEC_4 B1).
DEFAULT_BIND_HOST = "127.0.0.1"

#: The one value of `ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND` that accepts the
#: risk; compared exactly, like the deployment mode.
ACCEPTS_NETWORK_BIND = "1"

#: The one deployment mode that enables operator controls (§4.9 question 3).
#: Compared exactly: `m1`, ` M1` and `M1 ` are other values, never inferred.
OPERATOR_DEPLOYMENT_MODE = "M1"

#: What the two patient-level directories hold, in their refusals.
PATIENT_LEVEL_DATA = "patient-level data"

__all__ = [
    "ACCEPTS_NETWORK_BIND",
    "APART_NOT_KNOWN",
    "APART_WHY",
    "ApartNotKnown",
    "BindDecision",
    "CHOOSE_IN_DATA_LOCATIONS",
    "CHOOSE_THEM_IN_DATA_LOCATIONS",
    "CREATE_SUGGESTED",
    "DATA_LOCATIONS_TARGET",
    "DEFAULT_BIND_HOST",
    "DirectoryMissing",
    "DirectoryRefused",
    "DirectoryUncheckable",
    "ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND",
    "ENV_BIND_HOST",
    "ENV_DEPLOYMENT_MODE",
    "DATA_LOCATIONS",
    "ENV_INTAKE_DIR",
    "ENV_LOCAL_ENTRY",
    "ENV_REGISTRY",
    "ENV_SOURCES_DIR",
    "ENV_TRAINING_EVIDENCE_DIRS",
    "ENV_TRANSFER_DIR",
    "ENV_WORKSPACES_ROOT",
    "FIELD_NAMES",
    "GPU_LOCK_FILE_NAME",
    "IN_EFFECT",
    "GPU_LOCK_GUIDE",
    "GPU_LOCK_NOT_CHECKED",
    "GPU_LOCK_NOT_CONFIGURED",
    "GPU_LOCK_NOT_USABLE",
    "GPU_LOCK_NOTICE",
    "IMPORT_FOLDER",
    "INTAKE_DIR_NOTICE",
    "INTAKE_DIR_NOT_SET",
    "INTAKE_FORMAT",
    "KEPT_APART",
    "KeptApart",
    "LOCAL_ENTRY",
    "NO_IMPORT_FOLDER",
    "NO_RESULTS_REGISTRY",
    "NO_SOURCES_FOLDER",
    "NO_TRANSFER_FOLDER",
    "NO_WORKSPACES_FOLDER",
    "Notice",
    "OPEN_DATA_LOCATIONS",
    "OUTSIDE_REPOSITORY",
    "PLACE_ACTIONS",
    "PLACE_NAMES",
    "MODE_OFF_STATE",
    "OPERATOR_DEPLOYMENT_MODE",
    "REGISTRY_NOTICE",
    "RESULTS_REGISTRY",
    "SEVERAL_ACTIONS",
    "REGISTRY_NOT_SET",
    "REGISTRY_OPTION",
    "SAVED_VARIABLES",
    "SET_NOT_IN_EFFECT",
    "SOURCE_ENVIRONMENT",
    "SOURCE_LOCAL_DEFAULT",
    "SOURCE_SAVED",
    "SOURCES_DIR_NOTICE",
    "SOURCES_DIR_NOT_SET",
    "SOURCES_FOLDER",
    "SUGGESTED_SOURCES",
    "SUGGESTED_WORKSPACES",
    "Setting",
    "TRANSFER_DIR_MISSING_NOTICE",
    "TRANSFER_DIR_NOTICE",
    "TRANSFER_DIR_NOT_SET",
    "TRANSFER_DIR_NOT_THERE",
    "TRANSFER_FOLDER",
    "WORKSPACES_FOLDER",
    "WORKSPACES_ROOT_NOTICE",
    "WORKSPACES_ROOT_NOT_SET",
    "all_settings",
    "apart_values",
    "check_data_location",
    "check_operator_directory",
    "bind_is_loopback",
    "check_registry_root",
    "cohort_registry",
    "command_folder",
    "command_folders_apart",
    "configured",
    "deployment_mode",
    "deployment_registry_refusal",
    "environment_value",
    "gpu_lock_lead",
    "gpu_lock_location",
    "inherited_socket_bind",
    "intake_directory",
    "is_directory",
    "is_loopback_ip",
    "mode_off_why",
    "network_bind",
    "save_apart",
    "sources_directory",
    "startup_bind",
    "training_evidence_dirs",
    "transfer_directory",
    "workspaces_root",
    "write_apart",
    "written_place",
]


class DirectoryRefused(ValueError):
    """A directory an operator named is not one this rule accepts."""


class KeptApart(DirectoryRefused):
    """**Two data locations that overlap where Settings keeps them apart**
    (`KEPT_APART`; `command_folders_apart`, `write_apart`): a command's folders,
    or a write and a folder set (the write rule, 2026-12-16). `key` is the data
    location of the folder or the write refused, `other` the one it overlaps,
    so a surface that names no path can still say which two
    (`src.api.main`'s CUDA serving refusal)."""

    def __init__(self, message: str, *, key: str, other: str) -> None:
        super().__init__(message)
        self.key = key
        self.other = other


class ApartNotKnown(DirectoryRefused):
    """**A folder the kept-apart rule compares with is not known** (BACKLOG 120,
    fix round 1, F1, 2026-12-19): the saved settings file that would hold it
    cannot be read (a read the system refused, a directory in its place, content
    that cannot be parsed, a refused ``SHEPHERD_SETTINGS_FILE``), so whether a
    command's folder, a write or a value to save is apart from it cannot be
    told. Refused, never compared as nothing saved, which only an absent file
    is: until then the check skipped the folders saved in that file and let the
    write go ahead (`command_folders_apart`, `write_apart`, `save_apart`, Settings'
    Check). `other` is that data location; `refused_by_system` the read's class
    when the system refused it (`src.config.system_refusals`), else None."""

    def __init__(self, message: str, *, other: str,
                 refused_by_system: str | None = None) -> None:
        super().__init__(message)
        self.other = other
        self.refused_by_system = refused_by_system


class DirectoryUncheckable(DirectoryRefused):
    """A directory an operator named whose state cannot be learned: its stat or
    its resolve failed for a reason that does not say it is absent or cannot
    exist (a parent the account may not enter, an I/O error). It is neither
    shown to exist nor shown absent.

    A `DirectoryRefused`, so every required directory is refused for it as
    before. `training_evidence_dirs` alone keeps such an entry, as a place R10
    could not look in. `path` is the path checked: resolved when its resolve
    worked, else as given. `reason` is the refusal's class in our words
    (`system_refusals.words`; "<ErrorType>: <strerror>" until 2026-12-21,
    `_refused`)."""

    def __init__(self, message: str, *, path: Path, reason: str) -> None:
        super().__init__(message)
        self.path = path
        self.reason = reason


class DirectoryMissing(DirectoryRefused):
    """A directory an operator named with nothing at its resolved path: no
    file, no directory, no link (the package round, 2026-12-01, D.2: a
    transfer folder on a drive that is not plugged in, a desktop automount's
    ``/media/<account>/<label>`` gone with it). Its words are those of any
    directory that is not there ("does not exist or is not a directory"):
    a caller tells it apart by its type, never by the words. A
    `DirectoryRefused`, so every directory is refused for it as before; a
    path that holds something that is not a directory, or that cannot be
    reached as one (a parent that is a file), is not missing."""


#: The stat errors that say a path is not a directory and cannot be one: it is
#: not there, or not reachable as one (ENOENT, ENOTDIR, EBADF, ELOOP, as Python
#: 3.12's `Path.is_dir` reads them), or its name is too long to exist. Any
#: other error leaves its state unknown.
_NOT_A_DIRECTORY_ERRNOS = frozenset({
    errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP, errno.ENAMETOOLONG,
})
#: The Windows errors Python 3.12's `Path.is_dir` reads the same way: not
#: ready, an invalid name, a link that cannot be resolved.
_NOT_A_DIRECTORY_WINERRORS = frozenset({21, 123, 1921})


def is_directory(path: Any) -> bool:
    """Whether `path` is a directory, links followed, from one explicit stat.

    True: it is one. False: it is not and cannot be one -- absent, not a
    directory, a link loop, a name too long to exist, or a path the platform
    cannot encode.

    Explicit, because `Path.is_dir` does not keep one rule: from Python 3.14
    it answers False for every `OSError`, so a directory whose state is unknown
    would read as one that is not there.

    Raises:
        OSError: the state cannot be learned (any other stat error: a parent
            the account may not enter, an I/O error). The caller decides what
            that means for its directory; it is neither True nor False.
    """
    try:
        mode = Path(path).stat().st_mode
    except OSError as exc:
        if _cannot_be_a_directory(exc):
            return False
        raise
    except ValueError:  # an embedded null byte, or a path the platform cannot encode
        return False
    return stat.S_ISDIR(mode)


def _cannot_be_a_directory(exc: OSError) -> bool:
    """Whether a stat or resolve error says the path is not a directory and
    cannot be one, rather than leaving its state unknown."""
    return (exc.errno in _NOT_A_DIRECTORY_ERRNOS
            or getattr(exc, "winerror", None) in _NOT_A_DIRECTORY_WINERRORS)


def _link_loop(path: Path, exc: RuntimeError) -> OSError:
    """**The system's ``ELOOP`` that Python 3.12's `Path.resolve` raises as `RuntimeError`**
    ("Symlink loop from '<path>'"), as an `OSError` a refusal is classified by (N3's class
    `OTHER_CAUSE`), its cause the `RuntimeError`, which the service log keeps (K01 part 2, fix
    round 5, the fifth probe's F1; BACKLOG 123, 2026-12-21; `src.ontology.resolver._checked` reads
    a loop the same way). Until then the folder rule said "cannot be resolved (RuntimeError: Symlink
    loop from '<path>')" in every reader's words: a build's ``--sources-dir`` (its last words, its
    job record and the build form's "Not built" line), the start's refusal and Settings."""
    loop = OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
    loop.__cause__ = exc
    return loop


def _refused(exc: OSError, verb: str, what: str) -> tuple[str, str]:
    """**A check of a folder an operator named, refused by the system**: its class
    in our words for `verb` and the class's next step (N3's one classification,
    `system_refusals.refused_words`), never the exception's text, which carries
    the system's words and its path; `what` (the folder and the stage) and the
    exception written to the service log here, once. *Until 2026-12-21 (K01-P1-3,
    after the N3 merge) this was "<ErrorType>: <strerror>" (`_error_reason`), in
    every reader's words: a command's ``--sources-dir``, every data location's
    problem and the evidence folders' note.* *K01 part 2, fix round 4 (the fourth
    probe's I; BACKLOG 123, 2026-12-21): marked as said (`system_refusals.SAID`),
    since each caller says it by its class, so a build job whose ``--sources-dir``
    check the system refuses keeps the traceback out of its record and status ("An
    unexpected error … Ref: PermissionError" stood beside the refusal's words).*"""
    said, step = system_refusals.refused_words(exc, verb)
    logger.warning("%s (%s).", what, said, exc_info=exc, extra={system_refusals.SAID: True})
    return said, step


class Setting(NamedTuple):
    """One setting as read now.

    `value` is what is in effect: a string, a resolved `Path`, or a tuple; `None`
    when the setting is unusable. `problem` is why the feature that needs it is
    off, in words an operator can act on; `None` when it is usable. `note` is a
    remark that turns nothing off (an evidence directory kept although it
    cannot be checked, say). `unset`
    says the problem is that nothing is set at all, not a value that is set
    and refused; a caller tells the two apart by it, never by the words.
    `source` is where the value read came from (`SOURCE_ENVIRONMENT`,
    `SOURCE_SAVED`, `SOURCE_LOCAL_DEFAULT`), for a refused value too; None
    when nothing is set or the saved file that would hold it cannot be read.
    `variable` is the setting's environment variable whatever the source.
    `missing` (the package round, 2026-12-01): the value set names a folder
    with nothing at its path now (`DirectoryMissing`), for a setting whose
    reader says that as a state of its own (the transfer folder: its drive
    unplugged); the setting is not available, as for any refusal, and its
    `problem` is that reader's neutral words (`TRANSFER_DIR_NOT_THERE`), never
    a refusal's (review P2R-1, 2026-12-01). False for every other reader and
    every other refusal, told apart by this flag, never by the words.
    `refused_by_system` (BACKLOG 120, 2026-12-19): the saved settings file
    that would hold the value could not be read because the system refused
    the read, by its class (`src.config.system_refusals`), which a caller
    reads instead of the words (the GPU lock's check, `gpu_lock.lock_state`);
    None otherwise.
    """

    variable: str
    value: Any
    problem: Optional[str] = None
    note: Optional[str] = None
    unset: bool = False
    source: Optional[str] = None
    missing: bool = False
    refused_by_system: str | None = None

    @property
    def available(self) -> bool:
        return self.problem is None


def check_operator_directory(
    path: Any, *, what: str, holds: str, outside_repository: bool
) -> Path:
    """The directory `path` names, resolved, or a refusal.

    **Absolute,** because a relative path means whatever the working directory
    makes of it. **An existing directory,** because the operator creates it; a
    mistyped path must not become a directory nobody chose. With
    `outside_repository`, **outside the repository after `resolve()`** (D7), so a
    symlink into the tree is caught.

    Returns the resolved path, which every later step joins onto. `what` names
    the directory in the refusal ("the registry"); `holds` says what it holds
    ("patient-level data"), which is why it must be absolute.

    Whether it is a directory is `is_directory`'s one explicit stat. A path
    whose state cannot be learned, there or in its resolve, is
    `DirectoryUncheckable`, never read as absent.

    Raises:
        DirectoryUncheckable: its state cannot be learned (a parent the account
            cannot enter, an I/O error): "cannot be checked", or "cannot be
            resolved" when its resolve failed so, then the class and its step
            (`_refused`). A `DirectoryRefused`.
        DirectoryMissing: nothing is at its resolved path (`_nothing_at`), in
            the words of any directory that is not there. A `DirectoryRefused`.
        DirectoryRefused: naming the directory and which rule it fails. A resolve
            error that says it cannot be a directory (a link loop, Python 3.12's
            `RuntimeError` read as its ``ELOOP``: `_link_loop`) is said by N3's
            class for the resolve with its step, logged once (fix round 5, F1).
    """
    if not isinstance(path, (str, os.PathLike)):
        raise DirectoryRefused(f"{what} must be a path, got {path!r}")
    given = Path(path)
    if not given.is_absolute():
        raise DirectoryRefused(
            f"{what} {str(given)!r} is not an absolute path. It holds {holds}, so where it "
            "is must not depend on the working directory; give its absolute path."
        )
    try:
        resolved = given.resolve()
    except (OSError, RuntimeError, ValueError) as exc:  # a link loop: RuntimeError before 3.13
        if type(exc) is RuntimeError:
            exc = _link_loop(given, exc)
        if isinstance(exc, OSError) and not _cannot_be_a_directory(exc):
            said, step = _refused(exc, system_refusals.RESOLVE,
                                  f"{what} {given} cannot be resolved")
            raise DirectoryUncheckable(f"{what} {given} cannot be resolved ({said}). {step}",
                                       path=given, reason=said) from None
        if isinstance(exc, OSError):
            # It cannot be a directory (a link loop, a name that is not there), so it is refused
            # as one that is not (K8-6), said by N3's class for the resolve with its step, never
            # "(<ErrorType>: <the system's text>)" (K01 part 2, fix round 5, the fifth probe's F1).
            said, step = _refused(exc, system_refusals.RESOLVE,
                                  f"{what} {given} cannot be resolved")
            raise DirectoryRefused(f"{what} {given} cannot be resolved ({said}). {step}") from None
        raise DirectoryRefused(
            f"{what} {given} cannot be resolved ({type(exc).__name__}: {exc}).") from None
    if outside_repository:
        repo = REPO_ROOT.resolve()
        if resolved == repo or repo in resolved.parents:
            raise DirectoryRefused(
                f"{what} {given} resolves to {resolved}, inside the repository ({repo}). "
                f"{holds[:1].upper()}{holds[1:]} is never kept in the repository tree (D7); "
                "give a directory outside it."
            )
    try:
        directory = is_directory(resolved)
    except OSError as exc:
        said, step = _refused(exc, system_refusals.CHECK, f"{what} {given} cannot be checked")
        raise DirectoryUncheckable(f"{what} {given} cannot be checked ({said}). {step}",
                                   path=resolved, reason=said) from None
    if not directory:
        refusal = DirectoryMissing if _nothing_at(resolved) else DirectoryRefused
        raise refusal(
            f"{what} {given} does not exist or is not a directory. The operator creates it; "
            "nothing creates one, so a mistyped path cannot become a directory nobody chose."
        )
    return resolved


def _nothing_at(path: Path) -> bool:
    """Whether nothing at all is at `path` (no file, directory or link: its
    ``lstat`` says it does not exist), for a path `is_directory` found is not
    a directory. Anything else -- something there, a parent that is a file,
    an error that leaves the state unknown -- is not "nothing there"."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    return False


def check_registry_root(path: Any) -> Path:
    """The cohort registry's root, resolved, or a refusal: the one registry rule,
    applied to `--registry` (`validate_registry`) and to `SHEPHERD_REGISTRY`."""
    return check_operator_directory(
        path, what="the registry", holds=PATIENT_LEVEL_DATA, outside_repository=True
    )


def _environment(environ: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def _raw(environ: Optional[Mapping[str, str]], variable: str) -> Optional[str]:
    """The environment variable's value, or `None` when it is unset or empty.
    The environment only: the deployment mode, the local start's mark and the
    network-bind flag are read so, never from the saved file."""
    value = _environment(environ).get(variable)
    return value if value else None


# ---------------------------------------------------------------------------
# The one resolution of a data location (UI-06, 2026-11-16)
# ---------------------------------------------------------------------------
class _Field(NamedTuple):
    """A data location: its key in the saved settings file and its plain name
    in the reasons (`name`, `verb` agreeing with it)."""

    key: str
    name: str
    verb: str = "is"


_FIELDS = {
    ENV_WORKSPACES_ROOT: _Field(KEY_WORKSPACES_ROOT, "the workspaces folder"),
    ENV_REGISTRY: _Field(KEY_REGISTRY, "the results registry"),
    ENV_INTAKE_DIR: _Field(KEY_INTAKE_DIR, "the import folder"),
    ENV_SOURCES_DIR: _Field(KEY_SOURCES_DIR, "the source files folder"),
    ENV_TRANSFER_DIR: _Field(KEY_TRANSFER_DIR, "the transfer folder"),
    ENV_TRAINING_EVIDENCE_DIRS: _Field(KEY_TRAINING_EVIDENCE_DIRS,
                                       "the training evidence folders", "are"),
}
#: The environment variable of each key the saved settings file holds.
SAVED_VARIABLES = {field.key: variable for variable, field in _FIELDS.items()}
#: Each key's plain name in a sentence ("the workspaces folder").
FIELD_NAMES = {field.key: field.name for field in _FIELDS.values()}


class _Resolved(NamedTuple):
    """What `_resolve` found: the raw value (an environment string, or the
    saved file's string or tuple) and its source; or, with `raw` None, the
    saved file's problem when it cannot be read (with the class of a read the
    system refused, `refused_by_system`), else nothing set."""

    raw: Any
    source: Optional[str]
    problem: Optional[str] = None
    refused_by_system: str | None = None


def _resolve(environ: Optional[Mapping[str, str]], variable: str) -> _Resolved:
    """**The one read point of a data location**, for every reader here (the
    lists, the D8 check's settings, the GPU lock, the registry rule, the CLIs
    and the jobs the service starts): the environment variable when it is set
    and not empty (a start-time override, which always wins), else the saved
    settings file's **applied** value (`deployment_settings.read_saved`, from
    `environ`'s location only), else nothing.

    A saved file that cannot be read is a problem for this setting, naming the
    file and why, unless the environment sets it; it is never read as empty.
    Its next step is where it is corrected: its content in Settings, a file
    named at start where the service is started, and a read the system
    refused by the administrator, by its class (`SavedFile.next_step`: the
    open-file limit, the file's permissions, the service log; BACKLOG 120,
    whose class the answer carries). Nothing here writes a value into any
    environment."""
    raw = _raw(environ, variable)
    if raw is not None:
        return _Resolved(raw, SOURCE_ENVIRONMENT)
    field = _FIELDS[variable]
    saved = deployment_settings.read_saved(environ)
    if saved.problem is not None:
        return _Resolved(None, None, _not_known_words(saved, field.name), saved.refused_by_system)
    value = saved.applied.get(field.key)
    if value is None:
        return _Resolved(None, None)
    return _Resolved(value, SOURCE_SAVED)


def _not_known_words(saved: deployment_settings.SavedFile, name: str,
                     what: str = "is not known") -> str:
    """A saved settings file's problem for the folder `name` it would hold
    (`_resolve`, `apart_values`): the file's problem, the folder not known, and
    where it is corrected: its content in Settings, a file named at start where
    the service is started, a read the system refused by its class's step for
    the administrator (`SavedFile.next_step`)."""
    remedy = saved.next_step or (f"Fix it in {DATA_LOCATIONS}." if saved.path is not None
                                 else "Correct it where the service is started.")
    return f"{saved.problem}: {name} {what}. {remedy}"


def environment_value(key: str, environ: Optional[Mapping[str, str]] = None) -> Any:
    """What an explicit environment variable of `environ` (the process's when
    None) sets the data location `key` to, in the saved file's shape (a
    string; for the evidence folders a tuple, split by `os.pathsep`, empty
    entries skipped), or None when it sets nothing: `_resolve`'s first layer
    alone, for an apply that must not change a value this process does not
    read from the file (`settings_store.held_back`)."""
    raw = _raw(environ, SAVED_VARIABLES[key])
    if raw is None or key not in deployment_settings.LIST_KEYS:
        return raw
    return tuple(entry for entry in raw.split(os.pathsep) if entry)


def configured(variable: str, environ: Optional[Mapping[str, str]] = None) -> _Resolved:
    """What a data location is set to and from where, before its rule checks
    it: `_resolve`'s answer (the one read point), for a view that shows a
    refused value with what was set (`src/utils/deployment_view.py`). Its
    `raw` is the environment's string or the saved file's value."""
    return _resolve(environ, variable)


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _where(variable: str, source: Optional[str]) -> str:
    """The setting named with where its value came from, for a refusal:
    "the workspaces folder saved in Settings", or "... set at start (Ref: VAR)"."""
    field = _FIELDS[variable]
    if source == SOURCE_SAVED:
        return f"{field.name} saved in Settings"
    return f"{field.name} set at start (Ref: {variable})"


def _refusal(variable: str, source: Optional[str], reason: str, consequence: str) -> str:
    """A refused value's problem: which setting, from where, why, and what is
    off; a saved one says where to correct it."""
    text = f"{_cap(_where(variable, source))} {_FIELDS[variable].verb} refused: {reason} {consequence}"
    if source == SOURCE_SAVED:
        text += f" Correct it in {DATA_LOCATIONS}."
    return text


def _local_entry(environ: Optional[Mapping[str, str]]) -> bool:
    """Whether this is the local start: the launcher's mark is exactly
    `LOCAL_ENTRY` and the host passed to startup is a loopback bind."""
    return (_raw(environ, ENV_LOCAL_ENTRY) == LOCAL_ENTRY
            and bind_is_loopback(_environment(environ).get(ENV_BIND_HOST)))


#: Why the operator controls are off (`deployment_mode`): the state, then
#: why, in whole sentences, kept as parts so a line that names the controls
#: itself says the same (the launcher's "Operator controls : off, so …",
#: `mode_off_why`; T08 flow: it cut this lead off a sentence and printed the
#: rest in lower case after its own "off."). The value set is never
#: repeated: a read-only page may show it. Plain words first, the codes in
#: one trailing "Ref:" (the WebUI skill's §5; D8's reasons read the same
#: way, `operator_access.REF_MARK`).
MODE_OFF_STATE = "off, so this deployment is read-only"
#: Why, with no mode set.
MODE_NOT_SET_WHY = (
    "They turn on when the service is started from its desktop entry or launch_shepherd.sh "
    f"on this computer. Ref: {ENV_DEPLOYMENT_MODE}={OPERATOR_DEPLOYMENT_MODE} also turns them "
    "on, for a verified single-workspace deployment reached on the machine or through SSH "
    "forwarding"
)
#: Why, with a mode set at start that is not the operator mode.
MODE_NOT_M1_WHY = (
    "The deployment mode set at start is not the operator mode. A local start never "
    f"overrides it. Ref: {ENV_DEPLOYMENT_MODE} is not {OPERATOR_DEPLOYMENT_MODE} (the value "
    "is compared exactly)"
)
MODE_NOT_SET = f"Operator controls are {MODE_OFF_STATE}. {MODE_NOT_SET_WHY}"
MODE_NOT_M1 = f"Operator controls are {MODE_OFF_STATE}. {MODE_NOT_M1_WHY}"


def mode_off_why(mode: Setting) -> Optional[str]:
    """Why the operator controls are off, the whole sentences that
    `mode.problem` says after its state (`MODE_OFF_STATE`), for a line that
    names the controls itself; None while they are on. Told apart by
    `unset`, as a mode not set is told from one set and refused, never by
    the words."""
    if mode.available:
        return None
    return MODE_NOT_SET_WHY if mode.unset else MODE_NOT_M1_WHY


def deployment_mode(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """The deployment mode: `M1`, or `None` and the reason the operator
    controls are off. Never from the saved file.

    An explicit `SHEPHERD_DEPLOYMENT_MODE` decides: exactly `M1` enables (source
    ``environment``), anything else is read-only and **never upgraded** by the
    local start. Unset, the local start's default gives `M1` (source
    ``local-default``) when `SHEPHERD_LOCAL_ENTRY` is exactly ``1`` and the bind
    host passed to startup is loopback (`_local_entry`); else it is unset and
    read-only. Either way D8 still checks every request. The value set is not
    repeated in the reason, which a read-only page may show."""
    raw = _raw(environ, ENV_DEPLOYMENT_MODE)
    if raw is None:
        if _local_entry(environ):
            return Setting(ENV_DEPLOYMENT_MODE, OPERATOR_DEPLOYMENT_MODE,
                           source=SOURCE_LOCAL_DEFAULT)
        return Setting(ENV_DEPLOYMENT_MODE, None, MODE_NOT_SET, unset=True)
    if raw != OPERATOR_DEPLOYMENT_MODE:
        return Setting(ENV_DEPLOYMENT_MODE, None, MODE_NOT_M1, source=SOURCE_ENVIRONMENT)
    return Setting(ENV_DEPLOYMENT_MODE, OPERATOR_DEPLOYMENT_MODE, source=SOURCE_ENVIRONMENT)


def _directory_setting(
    environ: Optional[Mapping[str, str]], variable: str, *, unset: str,
    check: Callable[[str], Path], consequence: str, missing: Optional[str] = None,
) -> Setting:
    """A setting naming one directory, resolved by `_resolve`: unset, its
    saved file unreadable, refused by `check`, or resolved. With `missing`
    (the transfer folder's `TRANSFER_DIR_NOT_THERE`), a folder with nothing
    at its path (`DirectoryMissing`) is a state of its own: not available,
    `Setting.missing` set, and `missing` its problem, never the refusal's
    words, which tell the operator to create the folder (review P2R-1,
    2026-12-01: the text form, the route and the package service read this
    problem)."""
    found = _resolve(environ, variable)
    if found.problem is not None:
        return Setting(variable, None, found.problem, refused_by_system=found.refused_by_system)
    if found.raw is None:
        return Setting(variable, None, unset, unset=True)
    try:
        resolved = check(found.raw)
    except DirectoryRefused as exc:
        if missing is not None and isinstance(exc, DirectoryMissing):
            return Setting(variable, None, missing, source=found.source, missing=True)
        return Setting(variable, None, _refusal(variable, found.source, str(exc), consequence),
                       source=found.source)
    return Setting(variable, resolved, source=found.source)


#: The rules of the two directories other than the registry, by name, for the
#: readers and for a value to be saved (`check_data_location`).
_check_workspaces_root = partial(check_operator_directory, what="the workspaces root",
                                 holds="the workspaces", outside_repository=False)
_check_intake_directory = partial(check_operator_directory, what="the intake directory",
                                  holds=PATIENT_LEVEL_DATA, outside_repository=True)
_check_sources_directory = partial(check_operator_directory, what="the source files folder",
                                   holds="the source data", outside_repository=True)
_check_transfer_directory = partial(check_operator_directory, what="the transfer folder",
                                    holds="packages for another server", outside_repository=True)
#: Each data folder's rule, by its key in the saved settings file: the one a
#: value to be saved is checked by (`check_data_location`) and a folder a
#: command line names (`command_folder`).
_CHECKS: Mapping[str, Callable[[Any], Path]] = {
    KEY_WORKSPACES_ROOT: _check_workspaces_root, KEY_REGISTRY: check_registry_root,
    KEY_INTAKE_DIR: _check_intake_directory, KEY_SOURCES_DIR: _check_sources_directory,
    KEY_TRANSFER_DIR: _check_transfer_directory,
}

# ---------------------------------------------------------------------------
# A setting's state in parts (the WebUI's notices) and as one sentence
# ---------------------------------------------------------------------------
class Notice(NamedTuple):
    """**A setting's state said in parts** (the WebUI's first-use notices).
    The WebUI shows `summary` and `action` and keeps the rest one click away
    (`renderers.notice_block`); the CLI, the API and the logs keep the whole
    sentence (the ``*_NOT_SET`` constants), which is built from the same part
    strings, so no fact can drift between the two. A notice is chosen by a
    reader's ``unset`` flag (`workspaces.setting_notice`), never by its words.

    - `key`: which notice (``workspaces_root``, ``gpu_lock``, ``registry``):
      tests, de-duplication on one screen and the page's ``data-notice``;
    - `summary`: the state, one front-loaded sentence ("No workspaces folder
      is set.");
    - `short`: the state as a relation says it, lower case and without a
      full stop ("no workspaces folder is set": "Start disabled: …");
    - `action`: the next step, by its place in the GUI ("Choose one in
      Settings › Data locations");
    - `target`: where that step is, ``"<page>#<element id>"`` (the WebUI's
      link opens the page and focuses the element's heading);
    - `details`: term rows, ``"Term: text"`` each, the why and how behind
      "Details ›", no server path in them;
    - `ref`: the trailing reference line's items (the variable, a guide
      section);
    - `cause`: the key of the notice this one follows from (the GPU lock's
      is the workspaces folder's): one screen says them as one;
    - `name`: the setting's plain name, as Settings › Data locations names
      its row ("Results registry"); where several notices are said as one
      block, it heads this notice's rows under "Details ›", so the state is
      said once on the screen ("" for a notice that has no row there).
    """

    key: str
    summary: str
    short: str
    action: str
    target: str
    details: Tuple[str, ...]
    ref: Tuple[str, ...]
    cause: Optional[str] = None
    name: str = ""


#: Each data location's plain name (a notice's `name`; the Settings row's,
#: `deployment_view.FIELD_WORDS`).
WORKSPACES_FOLDER = "Workspaces folder"
RESULTS_REGISTRY = "Results registry"
IMPORT_FOLDER = "Import folder"
SOURCES_FOLDER = "Source files folder"
TRANSFER_FOLDER = "Transfer folder"
#: The parts the notices and the whole sentences share (`Notice`).
NO_WORKSPACES_FOLDER = "No workspaces folder is set"
NO_RESULTS_REGISTRY = "No results registry is set"
NO_IMPORT_FOLDER = "No import folder is set"
NO_SOURCES_FOLDER = "No source files folder is set"
NO_TRANSFER_FOLDER = "No transfer folder is set"
#: The format of an import source the import folder holds.
INTAKE_FORMAT = "shepherd-cases/1"
#: The Data locations button that makes the suggested folder
#: (`data_locations.CREATE_LABEL`).
CREATE_SUGGESTED = "Create suggested folder"
#: Where the GPU lock's rule is written down for an operator.
GPU_LOCK_GUIDE = "deployment guide §4.11"
#: The commands' option that names the registry.
REGISTRY_OPTION = "--registry"
#: Where the registry must be.
OUTSIDE_REPOSITORY = "a folder outside the repository"
#: The suggested workspaces folder in words (`deployment_settings.suggested_words`).
SUGGESTED_WORKSPACES = deployment_settings.suggested_words(KEY_WORKSPACES_ROOT)
SUGGESTED_SOURCES = deployment_settings.suggested_words(KEY_SOURCES_DIR)
#: The next step of every unset data location, and where it is in the GUI.
CHOOSE_IN_DATA_LOCATIONS = f"Choose one in {DATA_LOCATIONS}"
DATA_LOCATIONS_TARGET = "settings#shep-dl"
#: **One next step for several notices** (the WebUI's `notices_block`: a screen that says two
#: unset locations draws one link to their one place): their one action as several notices say
#: it (`SEVERAL_ACTIONS`; an action not listed reads the same for several), or, where their
#: actions differ, the place itself (`PLACE_ACTIONS`, by target). Chosen by the parts, never by
#: reading a sentence's words.
CHOOSE_THEM_IN_DATA_LOCATIONS = f"Choose them in {DATA_LOCATIONS}"
OPEN_DATA_LOCATIONS = f"Open {DATA_LOCATIONS}"
SEVERAL_ACTIONS = {CHOOSE_IN_DATA_LOCATIONS: CHOOSE_THEM_IN_DATA_LOCATIONS}
PLACE_ACTIONS = {DATA_LOCATIONS_TARGET: OPEN_DATA_LOCATIONS}
#: **Each place's name in the GUI**, by target, as every action to it names it (the actions above
#: are built from it): the WebUI draws it as one unit in its link, so a narrow line breaks the
#: link before the place, never inside it ("Settings ›" / "Data locations", the sweep's L7).
PLACE_NAMES = {DATA_LOCATIONS_TARGET: DATA_LOCATIONS}


def _relation(state: str) -> str:
    """A state's words as a relation says them: its first letter lower case."""
    return state[:1].lower() + state[1:]


#: Why nothing is listed with no workspaces folder set (`workspaces_root`).
#: It names the one suggested folder Settings offers
#: (`deployment_settings.suggested_words`), never another.
WORKSPACES_ROOT_NOT_SET = (
    f"{NO_WORKSPACES_FOLDER}, so the server lists no workspace. Choose the folder whose "
    f"subfolders are the workspaces in {DATA_LOCATIONS}; its {CREATE_SUGGESTED} makes "
    f"{SUGGESTED_WORKSPACES}. No default is assumed. "
    f"Ref: {ENV_WORKSPACES_ROOT}"
)
#: `WORKSPACES_ROOT_NOT_SET` in parts.
WORKSPACES_ROOT_NOTICE = Notice(
    key="workspaces_root",
    summary=f"{NO_WORKSPACES_FOLDER}.",
    short=_relation(NO_WORKSPACES_FOLDER),
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        "Workspaces: one per subfolder",
        "Unset: the server lists no workspace",
        f"Suggested: {SUGGESTED_WORKSPACES} ({CREATE_SUGGESTED})",
        "Default: none is assumed",
    ),
    ref=(ENV_WORKSPACES_ROOT,),
    name=WORKSPACES_FOLDER,
)


def workspaces_root(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_WORKSPACES_ROOT`, or the saved workspaces folder: the one
    directory whose subdirectories are the workspaces the server lists. It may
    be inside the repository (the repository's `data/workspaces/`, say), but
    only when named; the suggested one is `~/SHEPHERD-data/workspaces`."""
    return _directory_setting(
        environ, ENV_WORKSPACES_ROOT, unset=WORKSPACES_ROOT_NOT_SET,
        check=_check_workspaces_root,
        consequence="The server lists no workspace until it is corrected.",
    )


#: Why every managed GPU job is refused when no workspaces root is set
#: (`gpu_lock_location`; review of 8242b47, P2-4).
GPU_LOCK_NOT_CONFIGURED = (
    f"{NO_WORKSPACES_FOLDER}, so the GPU lock is not configured and every managed GPU "
    "job is refused rather than run without excluding the others. Choose the folder in "
    f"{DATA_LOCATIONS}: the lock is {GPU_LOCK_FILE_NAME} in it, the one file every process "
    f"that uses the folder takes ({GPU_LOCK_GUIDE}). Ref: {ENV_WORKSPACES_ROOT}"
)
#: `GPU_LOCK_NOT_CONFIGURED` in parts; it follows from the workspaces folder's
#: notice, so a screen that says that one says this one with it.
GPU_LOCK_NOTICE = Notice(
    key="gpu_lock",
    summary="GPU jobs are refused until a workspaces folder is set.",
    short="GPU jobs need a workspaces folder",
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        f"GPU lock: {GPU_LOCK_FILE_NAME} in the workspaces folder",
        "Taken by: every process that uses the folder",
        "GPU jobs: refused while it is unset, never run without the lock",
    ),
    ref=(ENV_WORKSPACES_ROOT, GPU_LOCK_GUIDE),
    cause=WORKSPACES_ROOT_NOTICE.key,
)
#: **The lead a GPU lock's problem is said with**, one set of words for the GPU
#: chip and the read-only deployment view (`gpu_lock_lead`; BACKLOG 120, fix round
#: 1, F4, 2026-12-19): a lock whose check the system refused (its own check, for
#: too many open files or another cause, or the read of the saved settings file
#: that names it, for any class: `gpu_lock.lock_state`'s ``refused_by_system``)
#: cannot be checked; any other problem means it cannot be used. Until then the
#: read-only view said "cannot be checked … until the settings file can be read"
#: and the chip "cannot be used … until it is fixed" for the same refused read;
#: until fix round 2 (G5) a permission refusal of that file led "cannot be used"
#: above its problem's "cannot be checked either", where CUDA said "cannot be
#: checked".
GPU_LOCK_NOT_CHECKED = ("The GPU lock cannot be checked: managed jobs are refused until the "
                        "server can check it.")
GPU_LOCK_NOT_USABLE = "The GPU lock cannot be used: managed jobs are refused until it is fixed."


def gpu_lock_lead(refused_by_system: str | None) -> str:
    """The lead of a GPU lock's problem (`GPU_LOCK_NOT_CHECKED`,
    `GPU_LOCK_NOT_USABLE`) by the class of the system's refusal it carries
    (`src.config.system_refusals`), as `gpu_lock.lock_state` gives it: any class
    (too many open files, another cause, a permission refusal of the saved
    settings file) is a lock not checked; every other problem (None), a lock
    not usable."""
    return (GPU_LOCK_NOT_CHECKED if refused_by_system in (OPEN_FILES, OTHER_CAUSE, PERMISSION)
            else GPU_LOCK_NOT_USABLE)


def gpu_lock_location(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """The deployment's GPU lock file (§6, "M5's boundaries"): **the one rule**
    the job runner, the formal CLIs and the dashboard's chip apply, through
    `src.utils.gpu_lock.lock_location`.

    **The workspaces root is the lock's one name** (root-cause review,
    P24-S1, and its verification): the lock is `.shepherd-gpu.lock` directly
    under the workspaces root in effect, as `workspaces_root` reads it (the
    environment's, else the saved one), so every process that names the
    deployment's root -- the service, a shell given the same root, and since
    2026-11-16 any process of the account that reads the saved settings --
    takes the one file, and the server's list and the lock never read that
    setting differently. No other setting names a lock:
    `SHEPHERD_GPU_LOCK_FILE`, which did, is no longer read, since a process
    configured with it (a service with no root, say) and one given only the
    root counted as configured, locked two files and ran side by side. The
    tests and the deployment probe take a lock of their own by naming a
    workspaces root of their own.

    **No root is a problem, not a default** (review of 8242b47, P2-4):
    `value` is None, `unset` True and `problem` says how to configure it, so
    every managed GPU job is refused rather than run without excluding the
    others. A root that is set but refused, or a saved file that cannot be
    read, is a problem too, never replaced by a default; one the system
    refused to read says the lock cannot be checked until the file can be
    read, with the read's class (`Setting.refused_by_system`, BACKLOG 120).

    **The limit one rule keeps**: each process names the lock from its own
    settings, so a process whose environment names another root takes another
    file and is not excluded. A saved root is changed only while nothing
    could be using the old lock (`settings_store.apply_saved`), and never by
    a service whose own start-up setting names another root, which would
    move every other process's lock away from the one it takes
    (`settings_store.held_back`); a taker checks after taking it that the
    location still holds (`gpu_lock.take_gpu_lock`).
    """
    root = workspaces_root(environ)
    if root.value is None:
        if root.unset:
            return Setting(ENV_WORKSPACES_ROOT, None, GPU_LOCK_NOT_CONFIGURED, unset=True)
        if root.refused_by_system:
            return Setting(ENV_WORKSPACES_ROOT, None, (
                f"{root.problem} The GPU lock under it cannot be checked either, so every "
                "managed GPU job is refused until the file can be read."),
                refused_by_system=root.refused_by_system)
        return Setting(ENV_WORKSPACES_ROOT, None, (
            f"{root.problem} The GPU lock under it cannot be used either, so every managed "
            "GPU job is refused until it is corrected."), source=root.source)
    return Setting(ENV_WORKSPACES_ROOT, root.value / GPU_LOCK_FILE_NAME, source=root.source)


#: Why the cohort features are off with no registry set (`cohort_registry`).
REGISTRY_NOT_SET = (
    f"{NO_RESULTS_REGISTRY}, so the features that read the cohort registry are off. "
    f"Choose it in {DATA_LOCATIONS}: {OUTSIDE_REPOSITORY}, the one the commands "
    f"take as {REGISTRY_OPTION}. Ref: {ENV_REGISTRY}"
)
#: `REGISTRY_NOT_SET` in parts.
REGISTRY_NOTICE = Notice(
    key="registry",
    summary=f"{NO_RESULTS_REGISTRY}.",
    short=_relation(NO_RESULTS_REGISTRY),
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        "Holds: the cohort versions and registered reports",
        "Off while unset: every feature that reads the registry",
        f"Where: {OUTSIDE_REPOSITORY}, the commands' {REGISTRY_OPTION}",
    ),
    ref=(ENV_REGISTRY,),
    name=RESULTS_REGISTRY,
)


def cohort_registry(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_REGISTRY`, or the saved results registry: the cohort registry,
    checked by the registry rule (`check_registry_root`: absolute, existing,
    outside the repository)."""
    return _directory_setting(
        environ, ENV_REGISTRY, unset=REGISTRY_NOT_SET,
        check=check_registry_root,
        consequence="The features that read the cohort registry are off until it is corrected.",
    )


def deployment_registry_refusal(registry: Path,
                                environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """`None` when `registry`, a registry root already resolved, is the
    deployment's registry -- the one `cohort_registry` resolves (the
    environment's `SHEPHERD_REGISTRY`, else the saved results registry), by
    the registry rule (`check_registry_root`) -- or why it is not, as a
    clause with no closing full stop, for the caller to put in its own sentence.

    **The one rule for which registry a report is registered from and a cohort
    version is measured in** (D5, D7, BACKLOG 37): `locate_store_report` asks it
    for every registration, the UI's included, and `measure_scorer.py` for every
    ``--cohort`` run, before either reads anything in the registry. Another
    directory keeps its own report store and usage history, which the service
    never reads.

    **Compared as resolved paths** (`Path.resolve()` on both sides): a link to
    the configured directory is that directory. Never by device and inode
    (`os.path.samefile`), which can be 0 for every file on some Windows volumes
    (WebDAV), where every directory would then compare equal and a copy would
    pass (cpython issue 78116). The cost falls on the safe side: the same
    directory reached through a bind mount or another mount resolves to another
    path and is refused, and the refusal names the path to use.

    **Unset, every such use is refused**: a process that names no registry
    cannot tell which registry is the deployment's, and accepting any would be
    the bypass this rule closes. Since 2026-11-16 a shell of the account the
    service runs as reads the saved registry too (BACKLOG 45), so a fresh SSH
    session is no longer that process. It reads this process's settings (or
    `environ`): a command run with the variable set to another directory on
    purpose uses that one. Like the store's other rules, it catches a registry
    reached by mistake; it does not make the store tamper-proof (D2).
    """
    found = _resolve(environ, ENV_REGISTRY)
    if found.problem is not None:
        return found.problem.rstrip().rstrip(".")
    if found.raw is None:
        return ("no results registry is set here, so which registry is the deployment's cannot "
                f"be told. Choose it in {DATA_LOCATIONS}, which the service and the commands "
                f"of the same account read, or set {ENV_REGISTRY} for this command to the "
                "service's value")
    raw = found.raw
    try:
        configured = check_registry_root(raw)
    except DirectoryRefused as exc:
        return f"{_where(ENV_REGISTRY, found.source)} is refused: {str(exc).rstrip().rstrip('.')}"
    if Path(registry) != configured:
        change = (f"choose it in {DATA_LOCATIONS}" if found.source == SOURCE_SAVED else
                  f"set {ENV_REGISTRY} to it for the service and here")
        return (f"the registry {registry} is not the deployment's: "
                f"{_where(ENV_REGISTRY, found.source)} is {raw}, which resolves to {configured}. "
                "Registries are compared by resolved path, so "
                "another directory is another registry whatever it holds, a copy of this one or "
                "the same directory reached through a bind mount or another mount. Use the path "
                f"under {configured}, or, if {registry} is now the deployment's registry, {change}")
    return None


#: Why no import source is offered with no import folder set.
INTAKE_DIR_NOT_SET = (
    f"{NO_IMPORT_FOLDER}, so no import source is offered. Choose it in "
    f"{DATA_LOCATIONS}: {OUTSIDE_REPOSITORY} where you place {INTAKE_FORMAT} "
    f"files. Ref: {ENV_INTAKE_DIR}"
)
#: `INTAKE_DIR_NOT_SET` in parts (the Test page's import drawer).
INTAKE_DIR_NOTICE = Notice(
    key="intake_dir",
    summary=f"{NO_IMPORT_FOLDER}.",
    short=_relation(NO_IMPORT_FOLDER),
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        f"Offers: the {INTAKE_FORMAT} files you place in it",
        "Until set: no import source is offered",
        f"Location: {OUTSIDE_REPOSITORY}",
    ),
    ref=(ENV_INTAKE_DIR,),
    name=IMPORT_FOLDER,
)


def intake_directory(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_INTAKE_DIR`, or the saved import folder: where the operator
    places `shepherd-cases/1` sources to import (D7), checked as the registry
    is: absolute, existing, outside the repository."""
    return _directory_setting(
        environ, ENV_INTAKE_DIR, unset=INTAKE_DIR_NOT_SET,
        check=_check_intake_directory,
        consequence="No import source is offered until it is corrected.",
    )


#: Why nothing can be downloaded, added or built with no source files folder
#: set (`sources_directory`; the Datasets round, 2026-11-29).
SOURCES_DIR_NOT_SET = (
    f"{NO_SOURCES_FOLDER}, so Datasets cannot download, add or build from source files. "
    f"Choose it in {DATA_LOCATIONS}: {OUTSIDE_REPOSITORY}, apart from the workspaces folder "
    f"and the results registry; its {CREATE_SUGGESTED} makes {SUGGESTED_SOURCES}. "
    f"Ref: {ENV_SOURCES_DIR}"
)
#: `SOURCES_DIR_NOT_SET` in parts.
SOURCES_DIR_NOTICE = Notice(
    key="sources_dir",
    summary=f"{NO_SOURCES_FOLDER}.",
    short=_relation(NO_SOURCES_FOLDER),
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        "Keeps: the ontology and annotation files, once by content",
        "Needed by: Datasets' downloads, added files and builds",
        f"Place: {OUTSIDE_REPOSITORY}, apart from the workspaces folder and the results "
        "registry",
        f"Suggested folder: {SUGGESTED_SOURCES} ({CREATE_SUGGESTED})",
    ),
    ref=(ENV_SOURCES_DIR,),
    name=SOURCES_FOLDER,
)

#: **The source files folder is kept apart** from the workspaces folder and the
#: results registry (the Datasets round, §2.1): it may not be one of them, lie
#: inside one or contain one. Inside the workspaces folder it would list as a
#: broken workspace (every visible subfolder is listed), and the registry's
#: versions and the source store must never hold each other's files. **The
#: transfer folder is kept apart** from those three and the import folder (the
#: package round, 2026-12-01, D.5): inside the workspaces folder every package
#: would list as a broken workspace, and inside the import folder packages would
#: sit among patient-level files. Each key and the keys it is kept apart from,
#: both ways (`check_data_location`'s ``beside``). The same overlap between the
#: registry and the workspaces folder is possible and left as it is (a BACKLOG
#: row).
KEPT_APART: Mapping[str, Tuple[str, ...]] = {
    KEY_SOURCES_DIR: (KEY_WORKSPACES_ROOT, KEY_REGISTRY, KEY_TRANSFER_DIR),
    KEY_WORKSPACES_ROOT: (KEY_SOURCES_DIR, KEY_TRANSFER_DIR),
    KEY_REGISTRY: (KEY_SOURCES_DIR, KEY_TRANSFER_DIR),
    KEY_INTAKE_DIR: (KEY_TRANSFER_DIR,),
    KEY_TRANSFER_DIR: (KEY_WORKSPACES_ROOT, KEY_REGISTRY, KEY_INTAKE_DIR, KEY_SOURCES_DIR),
}
#: **Why two folders are kept apart, by the newer key of the pair** (`_newer`: the later
#: in `PATH_KEYS`), whichever of the two is being set: the sentence an overlap's refusal
#: ends with (`_apart_refusal`).
APART_WHY: Mapping[str, str] = {
    KEY_SOURCES_DIR: ("The source files folder is kept apart from the workspaces folder and the "
                      "results registry, so neither lists the other's files: give a folder "
                      "outside each."),
    KEY_TRANSFER_DIR: ("The transfer folder is kept apart from the other data folders, so no "
                       "package lands among their files: give a folder outside each."),
}
#: **How a command's refusal of two of its folders says the fix** (the write rule,
#: 2026-12-16): the sentence after `APART_WHY`, naming both variables.
APART_FIX = "Name another folder, or correct the folders in {where} (Ref: {refs})."
#: **A write refused in the folder set for its purpose** (`write_apart`, the anchored
#: case): the place, the folder it would be written in, and the folder that one overlaps,
#: each with where it came from; why; the fix in Settings.
WRITE_IN_FOLDER = ("{what} {path} would be written in {folder} {root} ({root_from}), which "
                   "{relation} {other} {there} ({there_from}). {why} Correct one of the two in "
                   "{where} (Ref: {refs}). A variable set at start wins over Settings. Nothing "
                   "was moved or removed.")
#: **A write refused at a path no folder set for its purpose holds** (`write_apart`, the
#: path case): the place, the folder it overlaps, why, and the fix.
WRITE_AT_PATH = ("{what} {path} {relation} {other} {there} ({there_from}). {why} Name a place "
                 "outside it, or correct the folders in {where} (Ref: {refs}). Nothing was "
                 "moved or removed.")
#: **A folder, a write or a value to save that cannot be compared with a folder kept
#: apart from it, the saved settings file that holds that folder not read** (`ApartNotKnown`;
#: BACKLOG 120, fix round 1, F1, 2026-12-19): what is refused, then the folder's problem
#: (`_resolve`'s words: the file's problem, the class's next step for a read the system
#: refused, else where it is corrected).
APART_NOT_KNOWN = "{subject} cannot be checked against {other}, so it is not {done}: {problem}"


def _apart_not_known(subject: str, done: str, exc: ApartNotKnown) -> ApartNotKnown:
    """`APART_NOT_KNOWN` for `subject`, which `exc`'s folder is kept apart from."""
    return ApartNotKnown(APART_NOT_KNOWN.format(subject=subject, other=FIELD_NAMES[exc.other],
                                                done=done, problem=exc),
                         other=exc.other, refused_by_system=exc.refused_by_system)


def _newer(key: str, other: str) -> str:
    """The newer of two data locations (the later in `PATH_KEYS`): the one whose
    words say why a pair is kept apart (`APART_WHY`), and whose read refuses the
    pair's overlap (`_apart_in_effect`)."""
    return max(key, other, key=PATH_KEYS.index)


def _as_resolved(value: Any) -> Optional[Path]:
    """A value a folder is set to, resolved when that works, else as given;
    None for a value that is not an absolute path (it names no folder)."""
    try:
        path = Path(value)
    except TypeError:
        return None
    if not path.is_absolute():
        return None
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path


def written_place(target: Any) -> Path | None:
    """**The place the system writes for `target`**, as the write rule compares it:
    made absolute against the working directory without folding ``..``, then
    resolved (`_as_resolved`, as Settings resolves a folder); None for a value that
    is not a path.

    **A ``..`` after a link is the link's parent** (fix round 2 of the write rule,
    F8, 2026-12-16): the system follows ``X/lnk`` before it reads the ``..`` after
    it, so ``X/lnk/../x``, with ``lnk`` a link to ``T/inner``, is written at
    ``T/x``. `os.path.abspath` folds ``lnk/..`` away first, so the place compared
    was ``X/x``, apart from everything, and the write went into the transfer
    folder while Settings refused the same value. Reads nothing but the path's
    links; writes nothing."""
    try:
        path = Path(os.fspath(target))
    except TypeError:
        return None
    return _as_resolved(path.absolute())


def _apart_refusal(key: str, resolved: Path,
                   beside: Mapping[str, Iterable[Any]],
                   origins: Mapping[str, str] | None = None) -> str | None:
    """Why `resolved`, a folder `key` is to be set to, is not apart from a
    folder `KEPT_APART` keeps it from, as `beside` sets those (key -> every
    value it is set to); None when it is apart from each. `origins` (key ->
    where that folder came from, "--sources-dir", "in effect") follows each
    path it names, for a command's refusal (`command_folders_apart`)."""
    origins = origins or {}

    def said(name: str, path: Path, of: str) -> str:
        return f"{name} {path}" + (f" ({origins[of]})" if of in origins else "")

    for other in KEPT_APART.get(key, ()):
        for value in beside.get(other, ()) or ():
            there = _as_resolved(value)
            relation = None if there is None else _overlap(resolved, there)
            if relation is None:
                continue
            return (f"{said(_FIELDS[SAVED_VARIABLES[key]].name, resolved, key)} {relation} "
                    f"{said(FIELD_NAMES[other], there, other)}. "
                    f"{APART_WHY[_newer(key, other)]}")
    return None


def _overlap(resolved: Path, there: Path) -> str | None:
    """How the folder `resolved` overlaps `there`, both resolved, in
    `_apart_refusal`'s words: "is", "lies inside" or "contains"; None when
    they are apart.

    **The same folder by another path** (Codex's recheck of 116ce00c, round 2,
    2026-12-15): a bind mount or a volume mounted twice is not a link, so its
    path resolves to itself and the paths alone call the two apart. When the
    paths do, the folders and their parents are compared as the system knows
    them too (`_identity`: device and inode), and an overlap found so is said
    with ", by another path,". This only ever refuses more: an identity that
    cannot be read, or an inode of 0, compares nothing."""
    if there == resolved:
        return "is"
    if there in resolved.parents:
        return "lies inside"
    if resolved in there.parents:
        return "contains"
    mine, theirs = _identity(resolved), _identity(there)
    if mine is not None and mine == theirs:
        return "is, by another path,"
    if theirs is not None and any(_identity(parent) == theirs for parent in resolved.parents):
        return "lies inside, by another path,"
    if mine is not None and any(_identity(parent) == mine for parent in there.parents):
        return "contains, by another path,"
    return None


def _identity(path: Path) -> tuple[int, int] | None:
    """The folder at `path` as the system knows it (its device and inode),
    for `_overlap`; None when it cannot be read, or its inode is 0, which
    some Windows volumes give every file (where every folder would compare
    equal; the reason `deployment_registry_refusal` never tells a registry by
    it)."""
    try:
        found = os.stat(path)
    except (OSError, ValueError):
        return None
    return (found.st_dev, found.st_ino) if found.st_ino else None


def _apart_in_effect(key: str, resolved: Path,
                     environ: Optional[Mapping[str, str]]) -> None:
    """**A read refuses an overlap a start-up setting made** (a save cannot see a
    variable set at a later start): `resolved`, the folder `key` reads, against the
    folder each older key it is kept apart from (`KEPT_APART`, `_newer`) has in
    effect now, read by that key's own reader. The older folder's read does not look
    back, so of two folders that overlap only the newer one is refused (the source
    files folder, never the workspaces folder it lies in).

    Raises:
        DirectoryRefused: the overlap, in `_apart_refusal`'s words."""
    readers = {KEY_WORKSPACES_ROOT: workspaces_root, KEY_REGISTRY: cohort_registry,
               KEY_INTAKE_DIR: intake_directory, KEY_SOURCES_DIR: sources_directory}
    in_effect = {}
    for other in KEPT_APART.get(key, ()):
        if _newer(key, other) == key:
            value = readers[other](environ).value
            in_effect[other] = () if value is None else (value,)
    refusal = _apart_refusal(key, resolved, in_effect)
    if refusal is not None:
        raise DirectoryRefused(refusal)


def apart_values(key: str, saved: Any = None, environ: Optional[Mapping[str, str]] = None,
                 *, values: Optional[Mapping[str, Any]] = None) -> Dict[str, Tuple[Any, ...]]:
    """**Every value each folder `key` is kept apart from is set to**
    (`KEPT_APART`), for `check_data_location`'s ``beside``: the one given in
    the same save (`values`), the saved and the applied one (`saved`, a
    `deployment_settings.SavedFile`; read now from `environ`'s file when
    None), and the one a start-up setting of `environ` gives. A value of
    `values` that is None clears that key, so its saved value still counts
    until the save is written (the check is on the safe side).

    Raises:
        ApartNotKnown: the saved file cannot be read, so the folders saved in
            it are not known (BACKLOG 120, fix round 1, F1: they were taken
            for none saved, and Settings' Check said "Usable" and Create
            suggested folder made a folder its Save would refuse)."""
    if saved is None:
        saved = deployment_settings.read_saved(environ)
    values = values or {}
    out: Dict[str, Tuple[Any, ...]] = {}
    for other in KEPT_APART.get(key, ()):
        if saved.problem is not None:
            raise ApartNotKnown(
                _not_known_words(saved, FIELD_NAMES[other], "saved in it is not known"),
                other=other, refused_by_system=saved.refused_by_system)
        found = [values.get(other), saved.saved.get(other), saved.applied.get(other),
                 environment_value(other, environ)]
        out[other] = tuple(value for value in found if value is not None)
    return out


def sources_directory(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_SOURCES_DIR`, or the saved source files folder: where Datasets
    keeps the ontology and annotation files it downloads or is given, once
    by content (`src.kg.source_store`). Checked as the import folder is
    (absolute, existing, outside the repository), and **kept apart** from the
    workspaces folder and the registry in effect (`KEPT_APART`), whichever
    setting made them overlap: a save refuses the overlap, and a read refuses
    one a start-up setting made."""

    def check(raw: Any) -> Path:
        resolved = _check_sources_directory(raw)
        _apart_in_effect(KEY_SOURCES_DIR, resolved, environ)
        return resolved

    return _directory_setting(
        environ, ENV_SOURCES_DIR, unset=SOURCES_DIR_NOT_SET, check=check,
        consequence="Datasets cannot download, add or build from source files until it is "
                    "corrected.",
    )


#: Why no package can be exported or imported with no transfer folder set
#: (`transfer_directory`; the package round, 2026-12-01).
TRANSFER_DIR_NOT_SET = (
    f"{NO_TRANSFER_FOLDER}, so Datasets cannot export or import a package. Choose it in "
    f"{DATA_LOCATIONS}: usually the folder a USB drive is mounted at on this server, apart "
    "from the workspaces, source files and import folders and the results registry. "
    f"Ref: {ENV_TRANSFER_DIR}"
)
#: `TRANSFER_DIR_NOT_SET` in parts. Its term "Carries" stands for E.11's "Holds", which the
#: registry's notice says (each term once across the notices).
TRANSFER_DIR_NOTICE = Notice(
    key="transfer_dir",
    summary=f"{NO_TRANSFER_FOLDER}.",
    short=_relation(NO_TRANSFER_FOLDER),
    action=CHOOSE_IN_DATA_LOCATIONS,
    target=DATA_LOCATIONS_TARGET,
    details=(
        "Carries: packages of workspaces and models, for another server or from one",
        "Usually: the folder a USB drive is mounted at on this server",
        "Kept apart: from the workspaces, source files and import folders and the results "
        "registry",
    ),
    ref=(ENV_TRANSFER_DIR,),
    name=TRANSFER_FOLDER,
)
#: The parts the missing notice and its whole sentence share (`TRANSFER_DIR_NOT_THERE`).
_TRANSFER_NOT_THERE = "The transfer folder is not there now"
_PLUG_IN_OR_CHOOSE = ("Plug in its drive on the server, or choose another folder in "
                      f"{DATA_LOCATIONS}")
_KEPT_AS_IT_IS = ("kept as it is", "used again once the folder is there")
#: **The transfer folder set and not there now** (`Setting.missing`: its drive unplugged),
#: a neutral state of its own, never "not usable" (D.2): the folder stays set and is used
#: again once it is there.
TRANSFER_DIR_MISSING_NOTICE = Notice(
    key="transfer_dir_missing",
    summary=f"{_TRANSFER_NOT_THERE}.",
    short="the transfer folder is not there now",
    action=_PLUG_IN_OR_CHOOSE,
    target=DATA_LOCATIONS_TARGET,
    details=(f"Setting: {', '.join(_KEPT_AS_IT_IS)}",),
    ref=(ENV_TRANSFER_DIR,),
    name=TRANSFER_FOLDER,
)
#: **Why no package can be exported or imported while the transfer folder set is not there
#: now** (`Setting.missing`): `transfer_directory`'s problem then, from
#: `TRANSFER_DIR_MISSING_NOTICE`'s parts as `TRANSFER_DIR_NOT_SET` is from its notice's, so
#: the CLI's text, the route and the package service say the one neutral state, never a
#: refusal's words (review P2R-1, 2026-12-01). It quotes no value, so a viewer whose paths
#: are hidden reads it as it is.
TRANSFER_DIR_NOT_THERE = (
    f"{_TRANSFER_NOT_THERE}, so Datasets cannot export or import a package. "
    f"{_PLUG_IN_OR_CHOOSE}. The setting is {' and '.join(_KEPT_AS_IT_IS)}. "
    f"Ref: {ENV_TRANSFER_DIR}"
)


def transfer_directory(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_TRANSFER_DIR`, or the saved transfer folder: where Datasets writes a package
    for another server and reads one brought from one (the package round, 2026-12-01),
    usually the folder a USB drive is mounted at. Optional. Checked as the source files
    folder is (absolute, existing, outside the repository) and **kept apart** from the
    workspaces, import and source files folders and the registry in effect (`KEPT_APART`),
    whichever setting made them overlap. **Nothing at its path now** (the drive unplugged)
    is a state of its own: not available, `Setting.missing` set, and its problem
    `TRANSFER_DIR_NOT_THERE`, never a refusal's words. Save still requires the folder to be
    there, so it is chosen while the drive is mounted."""

    def check(raw: Any) -> Path:
        resolved = _check_transfer_directory(raw)
        _apart_in_effect(KEY_TRANSFER_DIR, resolved, environ)
        return resolved

    return _directory_setting(
        environ, ENV_TRANSFER_DIR, unset=TRANSFER_DIR_NOT_SET, check=check,
        consequence="Datasets cannot export or import a package until it is corrected.",
        missing=TRANSFER_DIR_NOT_THERE,
    )


def _check_evidence_dirs(entries: Iterable[str]) -> Tuple[Tuple[Path, ...], Optional[str]]:
    """The evidence directories `entries` name, resolved, in order, repeats
    kept once, and the note naming those whose state cannot be learned (kept
    in their place); `training_evidence_dirs` states the rule.

    Raises:
        DirectoryRefused: an entry is known not to be a usable directory."""
    resolved: list[Path] = []
    unchecked: list[str] = []
    for index, entry in enumerate((e for e in entries if e), start=1):
        try:
            directory = check_operator_directory(
                entry, what=f"evidence directory {index}", holds="training evidence",
                outside_repository=False,
            )
        except DirectoryUncheckable as exc:
            directory = exc.path
            if directory not in resolved:
                unchecked.append(f"{directory} ({exc.reason})")
        if directory not in resolved:
            resolved.append(directory)
    note = None
    if unchecked:
        # What a run does with it, no more: R10 names it only for inputs it
        # finds nowhere else (`r10.compute_r10`).
        them = "it" if len(unchecked) == 1 else "them"
        note = (f"Cannot be checked: {'; '.join(unchecked)}. R10 cannot look in {them}: "
                f"inputs found nowhere else read unverifiable, naming {them}.")
    return tuple(resolved), note


def training_evidence_dirs(environ: Optional[Mapping[str, str]] = None) -> Setting:
    """`SHEPHERD_TRAINING_EVIDENCE_DIRS` (separated by `os.pathsep`), or the
    saved training evidence folders (a list): R10 evidence directories (the
    measurement's `--training-evidence`).

    Optional: unset or empty is an empty tuple, usable. Empty entries (a
    doubled or trailing separator) are skipped, never read as the working
    directory. Each entry must be an absolute, existing directory; one known
    not to be (relative, absent, not a directory, a link loop, a name too long
    to exist, a path that cannot be encoded) refuses the whole setting (value
    `None`), so a run never goes ahead on part of what the operator listed. A
    saved settings file that cannot be read refuses it too.

    **An entry whose state cannot be learned** (`DirectoryUncheckable`: a
    parent this account may not enter, an I/O error) is neither refused nor
    dropped (K8-6 completion review, 2026-11-08): it is optional evidence, so it
    stays in the value, in its place (resolved when its resolve worked), and
    `note` names it with its reason; the setting stays available. A run is
    given it as `--training-evidence`, where R10 cannot look in it: a scope
    found elsewhere stays found, and only one found nowhere else names it, as
    `search_incomplete`. Repeats are kept once, by resolved path, in the order
    given.
    """
    found = _resolve(environ, ENV_TRAINING_EVIDENCE_DIRS)
    if found.problem is not None:
        return Setting(ENV_TRAINING_EVIDENCE_DIRS, None, found.problem,
                       refused_by_system=found.refused_by_system)
    if found.raw is None:
        return Setting(ENV_TRAINING_EVIDENCE_DIRS, ())
    entries = found.raw.split(os.pathsep) if isinstance(found.raw, str) else found.raw
    try:
        resolved, note = _check_evidence_dirs(entries)
    except DirectoryRefused as exc:
        return Setting(
            ENV_TRAINING_EVIDENCE_DIRS, None,
            _refusal(ENV_TRAINING_EVIDENCE_DIRS, found.source, str(exc),
                     "No evidence directory is offered until it is corrected."),
            source=found.source,
        )
    return Setting(ENV_TRAINING_EVIDENCE_DIRS, resolved, note=note, source=found.source)


def check_data_location(key: str, value: Any, *,
                        beside: Optional[Mapping[str, Iterable[Any]]] = None
                        ) -> Tuple[Any, Optional[str]]:
    """A value to be saved for the data location `key` (a key of the saved
    settings file), checked now by the rule its setting is read by:
    ``(resolved, note)``, the resolved directory (a tuple of them for the
    evidence folders; None when `value` sets nothing) and the note a reader
    would give. The value saved is the one given; each read checks it again,
    as an environment value is checked.

    With `beside` (`apart_values`: each folder `key` is kept apart from, and
    every value it is set to), the folder must also be apart from those
    (`KEPT_APART`): the save of the source files folder or the transfer
    folder, and of another folder either is kept apart from while it is set.

    Raises:
        ValueError: `key` is not a data location or `value` is not of its
            shape (`deployment_settings.normalise_value`).
        DirectoryRefused: the rule refuses it, saying why.
    """
    if key not in deployment_settings.KEYS:
        raise ValueError(f"{key!r} is not a data location")
    value = deployment_settings.normalise_value(key, value)
    if value is None:
        return None, None
    if key == KEY_TRAINING_EVIDENCE_DIRS:
        return _check_evidence_dirs(value)
    resolved = _CHECKS[key](value)
    refusal = _apart_refusal(key, resolved, beside or {})
    if refusal is not None:
        raise DirectoryRefused(refusal)
    return resolved, None


def all_settings(environ: Optional[Mapping[str, str]] = None) -> Tuple[Setting, ...]:
    """Every setting as read now, in the table's order, for a status view."""
    return (
        deployment_mode(environ),
        workspaces_root(environ),
        cohort_registry(environ),
        intake_directory(environ),
        sources_directory(environ),
        transfer_directory(environ),
        training_evidence_dirs(environ),
    )


# ---------------------------------------------------------------------------
# A command line's folder: its flag, else the one setting (DLU, 2026-12-09)
# ---------------------------------------------------------------------------
#: Each data folder's reader, by its key in the saved settings file.
_READERS: Mapping[str, Callable[[Optional[Mapping[str, str]]], Setting]] = {
    KEY_WORKSPACES_ROOT: workspaces_root, KEY_REGISTRY: cohort_registry,
    KEY_INTAKE_DIR: intake_directory, KEY_SOURCES_DIR: sources_directory,
    KEY_TRANSFER_DIR: transfer_directory,
}
#: Each data folder's state with nothing set, as its reader says it.
_NOT_SET = {KEY_WORKSPACES_ROOT: NO_WORKSPACES_FOLDER, KEY_REGISTRY: NO_RESULTS_REGISTRY,
            KEY_INTAKE_DIR: NO_IMPORT_FOLDER, KEY_SOURCES_DIR: NO_SOURCES_FOLDER,
            KEY_TRANSFER_DIR: NO_TRANSFER_FOLDER}


def command_folder(key: str, given: Any = None, *, flag: str,
                   environ: Optional[Mapping[str, str]] = None) -> Path:
    """**The folder a command line uses for the data location `key`** (a key
    of the saved settings file), resolved: the one setting, as the server
    reads it, unless the command names another (DLU round 2, 2026-12-09; the
    owner's item 1: the command lines use the shared settings, and a missing
    one is said, never replaced by another place).

    - `given`, the folder the command's `flag` names: checked by that
      folder's own rule (`_CHECKS`, the one a value to be saved is checked
      by: absolute, an existing directory, and for the results registry and
      the import, source files and transfer folders outside the repository
      after `resolve()`, as the server checks its own). The flag wins, as a
      variable set for the command does, and no setting is read for it (the
      folders a command uses are then kept apart together,
      `command_folders_apart`, B3, 2026-12-15);
    - else the folder in effect, read by the server's own reader of `key`
      (`_READERS`: the variable set for this command, else the folder saved
      in Settings › Data locations), with every check that reader applies
      (the source files and transfer folders kept apart from the others too);
    - else a refusal that names the setting and the flag. **Never a default
      path**, in the repository or anywhere else.

    A job the service starts is always given its folders by flag (the service
    resolved them once), so its child reads no settings here.

    Raises:
        DirectoryRefused: the folder `given` fails its rule, or none is given
            and the setting is not set, its saved file cannot be read, or the
            value set is refused (its reader's words, then the flag).
    """
    if given is not None:
        return _CHECKS[key](given)
    setting = _READERS[key](environ)
    if setting.available:
        return Path(setting.value)
    if setting.unset:
        raise DirectoryRefused(
            f"{_NOT_SET[key]}, and {flag} is not given. Name the folder with {flag} DIR, or "
            f"choose it in {DATA_LOCATIONS} (Ref: {SAVED_VARIABLES[key]}, which a command run "
            "with it set reads first). No folder is assumed.")
    said = setting.problem.rstrip()
    raise DirectoryRefused(f"{said}{'' if said.endswith('.') else '.'} Or name the folder with "
                           f"{flag} DIR.")


#: Where a folder a command uses came from, when no flag named it.
IN_EFFECT = "in effect"
#: Where a folder a command's folder is compared with came from when it is set
#: but its own reader refuses it for an overlap (`_set_folder`; 2026-12-15).
SET_NOT_IN_EFFECT = "set, not in effect"


def command_folders_apart(folders: Mapping[str, Any], *, flags: Mapping[str, str],
                          in_effect: bool = True,
                          environ: Mapping[str, str] | None = None,
                          workspace: tuple[Any, str] | None = None,
                          writes: Iterable[tuple[str, Any, str]] = ()) -> None:
    """**The folders one command uses are kept apart as Settings keeps them**
    (`KEPT_APART`; Codex's review of 4b0e5b83, B3, 2026-12-15). Until then a
    folder named by its flag was checked alone (`command_folder`), so
    ``--sources-dir`` or ``--transfer-dir`` naming the workspaces folder in
    effect put source files or a package among the workspaces, where Settings
    refuses the same folder.

    `folders` maps each data location key the command uses to the folder it
    resolved (`command_folder`: named by its flag, else the one in effect;
    None for one it does not use); `flags` maps the keys a flag named to that
    flag, which a refusal says. Each folder is checked against each older
    folder `KEPT_APART` keeps it from (`_newer`: of two that overlap, the
    newer is refused, as a read refuses it, `_apart_in_effect`): the
    command's own for that key, else, with `in_effect`, the one in effect now,
    read by its own reader. The same folder, either inside the other, and a
    link that resolves to the other are refused, the paths compared resolved,
    as a save and a read compare them. A combination Settings allows is
    allowed. Called once every folder is resolved and before anything is
    written.

    **Each pair is checked whichever of the two the command uses** (Codex's
    recheck of 116ce00c, 2026-12-15): every `KEPT_APART` pair with a folder of
    this command is checked once, the command's own folder on each side it
    has one, else the folder in effect. Until then only a pair whose newer
    folder was the command's was checked, so a command's folder that is the
    older of a pair was never compared with the newer one in effect:
    ``import_package.py --workspaces-root`` naming the source files folder in
    effect published the workspace there, and ``acquire_sources.py
    --sources-dir`` naming the transfer folder in effect kept the file there.
    Reading a folder in effect for the check uses it for nothing else: a
    source or a test result the command was not asked to add is still not
    added. `workspace` (`export_package.py`'s, with where it came from) is the
    one workspace the command reads, kept apart from the transfer folder as
    the workspaces folder is, so no package is written inside the workspace it
    carries, nor the workspace read from inside the transfer folder; the
    folders beside a workspace named by its path are not taken for a
    workspaces folder.

    **The folder set is compared too, named or not** (Codex's recheck of
    116ce00c, round 2, 2026-12-15). A folder named by its flag is compared
    with the other side's folder in effect as well as with the other side's
    own: a flag naming the other folder elsewhere does not move the folder
    in effect, so ``import_package.py --workspaces-root S --sources-dir O``,
    S the source files folder in effect, still published the workspace among
    its files. And the other side is the folder set even when its own reader
    refuses it for overlapping an older folder in effect (`_set_folder`,
    "set, not in effect"): that refusal had left the pair unchecked, so a
    variable set for the command, or two folders applied at one path, let
    the files land in the folder Settings refuses. Two folders only in
    effect are not compared here: that is Settings' own check.

    **A write is kept apart as its folder is** (`writes`; the write rule, Codex's
    rule of 2026-12-16, CONFIG_AUTHORITY.md): each item is ``(key, target, what)``,
    a place this command writes for the data location `key` (a new workspace, a
    run, the GPU lock, a report, a package) and the words that name it ("The
    workspace"). The place compared is decided by one anchor rule: when `target`
    is, or lies inside, a folder set for `key` (the command's own, else the one
    set, in effect or not: `_set_folder`), that folder is compared, and then
    `target` itself, resolved (a folder mounted inside it is seen: `_write_refusal`);
    otherwise `target` alone, and the folders beside a path are never taken for
    one of `key`. It is compared with every folder set for each key `KEPT_APART`
    keeps `key` from, the command's own and, with `in_effect`, the one set. So
    a workspace by name or by path, the demo's default, a service build and the
    GPU lock agree for one real place under one set of settings. A write is
    checked after the folders' pairs and before the workspace below.

    `in_effect` is False **only for a data job the runner started**
    (`src.utils.job_progress.started_by_runner`: the runner's pid is this
    process's parent, and its record, open and owned by that pid, names the
    progress file this process was given), whose folders
    `TrainingManager.start_data_job` kept apart with `in_effect` True in its one
    reading before it started the child. The job then compares the folders it
    is given and reads no setting: one changed since does not change its choice,
    and a write with no folder of its own is compared with nothing. A
    ``--progress-file`` given by hand proves nothing (BACKLOG 107).

    Raises:
        KeptApart: two folders overlap, in `_apart_refusal`'s words (the newer
            of the two first, the transfer folder before the workspace), each
            path followed by its flag, "in effect" or "set, not in effect",
            then how to fix it (`APART_FIX`); or a write overlaps a folder kept
            apart from its own (`WRITE_IN_FOLDER`, `WRITE_AT_PATH`). A
            `DirectoryRefused`.
        ApartNotKnown: a folder set that one of them must be compared with
            would come from the saved settings file, which cannot be read
            (`APART_NOT_KNOWN`; BACKLOG 120, fix round 1, F1): never taken for
            nothing set, which only an absent file is. A folder not known that
            nothing of this command is compared with refuses nothing.
    """
    own = {key: (Path(value), flags.get(key, IN_EFFECT))
           for key, value in folders.items() if value is not None}
    read: dict[str, tuple[Path | None, Any] | None] = {}

    def sides(key: str) -> list[tuple[Path | None, Any, bool]]:
        """`key`'s folders to compare, the command's own first: (path, where
        it came from, whether it is the command's); a folder set that is not
        known (`_set_folder`'s `ApartNotKnown`) as (None, that refusal, False),
        refused by the comparison that needs it."""
        out = [(*own[key], True)] if key in own else []
        if in_effect and (key not in own or key in flags):
            if key not in read:
                try:
                    read[key] = _set_folder(key, environ)
                except ApartNotKnown as exc:
                    read[key] = (None, exc)
            if read[key] is not None:
                out.append((*read[key], False))
        return out

    for key in PATH_KEYS:
        for other in KEPT_APART.get(key, ()):
            if _newer(key, other) != key or (key not in own and other not in own):
                continue
            for mine, mine_from, mine_own in sides(key):
                for there, there_from, there_own in sides(other):
                    if not (mine_own or there_own):
                        continue
                    if mine is None or there is None:
                        # The command's own folder, against a folder set that is not known.
                        name, (path, came_from), not_known = (
                            (FIELD_NAMES[other], (there, there_from), mine_from) if mine is None
                            else (FIELD_NAMES[key], (mine, mine_from), there_from))
                        raise _apart_not_known(f"{name} {path} ({came_from})", "used",
                                               not_known)
                    refusal = _apart_refusal(key, mine, {other: (there,)},
                                             {key: mine_from, other: there_from})
                    if refusal is not None:
                        fix = APART_FIX.format(where=DATA_LOCATIONS, refs=(
                            f"{SAVED_VARIABLES[key]}, {SAVED_VARIABLES[other]}"))
                        raise KeptApart(f"{refusal} {fix}", key=key, other=other)
    for key, target, what in writes:
        _write_refusal(key, target, what, sides)
    transfers = sides(KEY_TRANSFER_DIR) if workspace is not None else []
    if not transfers:
        return
    (transfer, transfer_from, _own), there = transfers[0], _as_resolved(workspace[0])
    if transfer is None:
        raise _apart_not_known(f"the workspace {workspace[0]} ({workspace[1]})", "used",
                               transfer_from)
    relation = None if there is None else _overlap(transfer, there)
    if relation is not None:
        fix = APART_FIX.format(where=DATA_LOCATIONS, refs=SAVED_VARIABLES[KEY_TRANSFER_DIR])
        raise KeptApart(
            f"{FIELD_NAMES[KEY_TRANSFER_DIR]} {transfer} ({transfer_from}) "
            f"{relation} the workspace {there} ({workspace[1]}). "
            f"{APART_WHY[KEY_TRANSFER_DIR]} {fix}",
            key=KEY_TRANSFER_DIR, other=KEY_WORKSPACES_ROOT)


def _write_refusal(key: str, target: Any, what: str,
                   sides: Callable[[str], list[tuple[Path | None, Any, bool]]]) -> None:
    """One write of `command_folders_apart`'s `writes`: `target`, written for the
    data location `key`, judged by the anchor rule against `sides` (that call's
    folders, the command's own first, then the one set).

    **The target itself is compared too** (fix round 1 of the write rule, F1,
    2026-12-16): when it lies in the folder set for `key`, that folder is compared
    first, then the target's own resolved path. Only the identity can tell them
    apart: a source files or transfer folder bind-mounted whole inside the
    workspaces folder (``W/mnt``) leaves the workspaces folder apart from it, while
    ``W/mnt/x`` lies inside it by another path, and was written into while the
    same place reached outside the workspaces folder, or through a link, was
    refused. By path, an overlap of the target is always one of its folder too.
    The target is the place the system writes (`written_place`: a ``..`` after a
    link is not folded away first; fix round 2, F8).

    Raises:
        KeptApart: the place compared overlaps a folder `KEPT_APART` keeps `key`
            from (`WRITE_IN_FOLDER`, `WRITE_AT_PATH`).
        ApartNotKnown: the folder set for `key`, or one `key` is kept apart from,
            would come from the saved settings file, which cannot be read, so the
            place compared cannot be told or compared (BACKLOG 120, fix round 1,
            F1)."""
    path = written_place(target)
    if path is None:
        return
    anchor = None
    for root, root_from, _own in sides(key):
        if root is None:
            raise _apart_not_known(f"{what} {path}", "written", root_from)
        relation = _overlap(path, root)
        if relation is not None and not relation.startswith("contains"):
            anchor = (root, root_from)
            break
    places = [(anchor, anchor[0])] if anchor is not None else []
    for place_anchor, place in [*places, (None, path)]:
        for other in KEPT_APART.get(key, ()):
            for there, there_from, _own in sides(other):
                if there is None:
                    raise _apart_not_known(f"{what} {path}", "written", there_from)
                relation = _overlap(place, there)
                if relation is None:
                    continue
                words = {"what": what, "path": path, "relation": relation,
                         "other": FIELD_NAMES[other], "there": there, "there_from": there_from,
                         "why": APART_WHY[_newer(key, other)], "where": DATA_LOCATIONS}
                if place_anchor is not None:
                    raise KeptApart(WRITE_IN_FOLDER.format(
                        folder=FIELD_NAMES[key], root=place_anchor[0],
                        root_from=place_anchor[1],
                        refs=f"{SAVED_VARIABLES[key]}, {SAVED_VARIABLES[other]}", **words),
                        key=key, other=other)
                raise KeptApart(WRITE_AT_PATH.format(refs=SAVED_VARIABLES[other], **words),
                                key=key, other=other)


def write_apart(key: str, target: Any, *, what: str,
                environ: Mapping[str, str] | None = None) -> None:
    """**A write for the data location `key` into `target` is allowed only where
    Settings would allow that folder** (the write rule, Codex's rule of
    2026-12-16; CONFIG_AUTHORITY.md): `command_folders_apart` with this one
    write and no folder of a command's own, compared with every folder set (in
    effect, or set and not in effect). The one check the shared writers call
    just before their first file change (the workspace publish, the run
    directory, the GPU lock, the registry's writers, the evaluation record, the
    source store, the package, the gene fixture; through
    `src.utils.job_progress.job_write_apart` where a data job the runner started
    may call it), so a new entry gets it by reusing them. Reads nothing but the
    settings; writes nothing.

    `what` names the place in the refusal ("The workspace", "The GPU lock").

    Raises:
        KeptApart: the place overlaps a folder `KEPT_APART` keeps `key` from. A
            `DirectoryRefused`, so a `ValueError`; nothing was written.
        ApartNotKnown: a folder it is compared with would come from the saved
            settings file, which cannot be read (BACKLOG 120, fix round 1, F1);
            a `DirectoryRefused` too, and nothing was written."""
    command_folders_apart({}, flags={}, environ=environ, writes=((key, target, what),))


def save_apart(key: str, value: Any, environ: Mapping[str, str] | None = None) -> None:
    """**The Save's own check of `value` for `key` against the folders it is kept
    apart from**, on a folder that need not exist yet: `check_data_location`'s
    ``beside`` as a Save builds it (`apart_values`: each of those folders as it is
    saved, applied and set at start), compared as the Save compares
    (`_apart_refusal`). For Settings' Create suggested folder (fix round 1 of the
    write rule, F4), whose folder is made only where the Save after it would allow
    it: `write_apart` compares the folders set now, which leave out a value saved
    but not applied yet, and one applied but overridden at start. Reads the
    settings only; writes nothing.

    Raises:
        DirectoryRefused: the Save's refusal, in its words.
        ApartNotKnown: the saved settings file cannot be read, so the folders
            saved in it are not known (`apart_values`; BACKLOG 120, fix round 1,
            F1), which the Save after it refuses too."""
    resolved = written_place(value)
    if resolved is None:
        return
    try:
        beside = apart_values(key, environ=environ)
    except ApartNotKnown as exc:
        raise _apart_not_known(f"{FIELD_NAMES[key]} {resolved}", "made", exc) from None
    refusal = _apart_refusal(key, resolved, beside)
    if refusal is not None:
        raise DirectoryRefused(refusal)


def _set_folder(key: str, environ: Mapping[str, str] | None) -> tuple[Path, str] | None:
    """**The folder `key` is set to now**, for `command_folders_apart`, with
    where it came from: its reader's (`_READERS`), "in effect"; else, when
    that reader refuses it only for overlapping an older folder in effect
    (`_apart_in_effect`), the value set (`_resolve`) as the key's own rule
    resolves it (`_CHECKS`), "set, not in effect"; else None (nothing set,
    or a value its own rule refuses, which names no folder).

    The value set is read first (`_resolve`), so the reader after it reads the
    same file, from its cache.

    Raises:
        ApartNotKnown: the value would come from the saved settings file, which
            cannot be read (`_resolve`'s problem: the class's next step for a
            read the system refused): the folder set is not known, never
            nothing set (BACKLOG 120, fix round 1, F1: until then None, so a
            write Settings keeps apart from that folder went ahead)."""
    found = _resolve(environ, SAVED_VARIABLES[key])
    if found.problem is not None:
        raise ApartNotKnown(found.problem, other=key, refused_by_system=found.refused_by_system)
    if found.raw is None:
        return None
    setting = _READERS[key](environ)
    if setting.value is not None:
        return Path(setting.value), IN_EFFECT
    try:
        return _CHECKS[key](found.raw), SET_NOT_IN_EFFECT
    except DirectoryRefused:
        return None


# ---------------------------------------------------------------------------
# Loopback, and the network bind (SPEC_4 §3.1, B1)
# ---------------------------------------------------------------------------
def is_loopback_ip(text: Any) -> bool:
    """Whether `text` is an IP address literal on the loopback network:
    127.0.0.0/8, ``::1``, or an IPv4-mapped IPv6 form of one
    (``::ffff:127.0.0.1``, which a dual-stack socket reports and which
    `ipaddress` itself does not call loopback). A name, ``localhost``
    included, is not an address and answers False; so does anything that
    is not a string.
    """
    if not isinstance(text, str):
        return False
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped is not None and mapped.is_loopback


def bind_is_loopback(host: Any) -> bool:
    """Whether a bind address keeps the service on this machine: a loopback
    address literal (`is_loopback_ip`, brackets around an IPv6 literal
    allowed) or the name ``localhost``. The wildcards (``0.0.0.0``, ``::``,
    an empty host) and every other name or address are not, since what they
    reach cannot be told from here."""
    if not isinstance(host, str):
        return False
    text = host.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return text.lower() == "localhost" or is_loopback_ip(text)


class BindDecision(NamedTuple):
    """Whether the service may bind `host`: `allowed`, and `message`, the
    refusal or, for an accepted network bind, the warning to show (`None`
    for a loopback bind)."""

    host: str
    allowed: bool
    message: Optional[str]


def network_bind(host: Any, environ: Optional[Mapping[str, str]] = None) -> BindDecision:
    """SPEC_4 §3.1's bind guard for one bind address.

    A loopback bind (`bind_is_loopback`) is allowed. Any other is refused
    unless `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND` is exactly ``1``:
    the service has no authentication, so a network bind is reachable by
    whoever reaches the address. The flag is **risk acceptance, not a
    control**, and the warning says so; it never lifts D8's checks, so
    operator controls stay refused for requests that do not arrive on
    loopback. Read at each call, never from a request.

    Not covered, and not claimed (SPEC_4 §3.1): a uvicorn started by hand
    with ``--host``, which nothing in the application can read.
    """
    shown = host if isinstance(host, str) else repr(host)
    if bind_is_loopback(host):
        return BindDecision(shown, True, None)
    where = "all interfaces" if shown.strip() in ("", "0.0.0.0", "::", "[::]") else shown
    if _accepts_network_bind(environ):
        return BindDecision(shown, True, (
            f"binding {where}, which is not loopback: the service is reachable from the "
            f"network with no authentication, accepted by "
            f"{ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND}={ACCEPTS_NETWORK_BIND}. That is risk "
            "acceptance, not a control: it authenticates nobody. Operator controls stay "
            "refused for every request that does not arrive on loopback (D8)."))
    return BindDecision(shown, False, (
        f"refusing to bind {where}: an address other than loopback makes the service "
        "reachable from the network, and it has no authentication. Bind "
        f"{DEFAULT_BIND_HOST} (the default) and reach it on the machine or through SSH "
        "forwarding to localhost, or, to accept that risk, set "
        f"{ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND}={ACCEPTS_NETWORK_BIND} (risk acceptance, "
        "not a control; operator controls stay refused off loopback). Nothing was started."))


def _accepts_network_bind(environ: Optional[Mapping[str, str]]) -> bool:
    """Whether the risk of a network bind is accepted: the flag is exactly ``1``."""
    return _raw(environ, ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND) == ACCEPTS_NETWORK_BIND


def inherited_socket_bind(fd: Any, environ: Optional[Mapping[str, str]] = None) -> BindDecision:
    """§3.1's bind guard for a server handed a listening socket (uvicorn
    ``--fd``, as systemd socket activation passes one). Its address is not
    read here, and a socket unit's ``ListenStream=8264`` listens on every
    interface, so it counts as a network bind: refused unless
    `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND` is exactly ``1``, and
    then allowed with `network_bind`'s warning."""
    shown = f"the inherited socket (file descriptor {fd})"
    if _accepts_network_bind(environ):
        return BindDecision(shown, True, (
            f"serving on {shown}, whose address is not read here, so it counts as a network "
            "bind: the service may be reachable from the network with no authentication, "
            f"accepted by {ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND}={ACCEPTS_NETWORK_BIND}. That "
            "is risk acceptance, not a control: it authenticates nobody. Operator controls stay "
            "refused for every request that does not arrive on loopback (D8)."))
    return BindDecision(shown, False, (
        f"refusing to serve on {shown}: its address is not read here, so it counts as a "
        "network bind, which would make the service reachable from the network with no "
        f"authentication. Bind {DEFAULT_BIND_HOST} (the default, with --host) and reach it on "
        "the machine or through SSH forwarding to localhost, or, to accept that risk, set "
        f"{ENV_ACCEPT_UNAUTHENTICATED_NETWORK_BIND}={ACCEPTS_NETWORK_BIND} (risk acceptance, "
        "not a control; operator controls stay refused off loopback). Nothing was started."))


def startup_bind(environ: Optional[Mapping[str, str]] = None) -> Optional[BindDecision]:
    """§3.1's third enforcement point: `network_bind` for the host the
    launcher or `src.api.main:main()` passed to application startup
    (`ENV_BIND_HOST`; an empty value is the empty ``--host=``, which binds
    every interface), or `None` when none was passed. Both set it to the host
    they bind after applying the same rule, so startup refuses only a host
    passed in without that check. A uvicorn started by hand passes none and
    is not checked (SPEC_4 §3.1: not covered, and not claimed)."""
    host = _environment(environ).get(ENV_BIND_HOST)
    if host is None:
        return None
    return network_bind(host, environ)
