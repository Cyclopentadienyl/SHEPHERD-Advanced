"""
One GPU lock per deployment (M5)
================================
Managed training and evaluation jobs, and the service's CUDA inference,
exclude each other through one lock file per deployment, whatever the
workspace (`docs/working/PLAN_TEST_RESULTS.md` §6, "M5's boundaries"). The jobs
the WebUI or the API start through the job runner
(`src/api/services/training_manager.py`) and the formal CLIs
(`scripts/train_model.py`, `scripts/measure_scorer.py`,
`scripts/setup_demo.py --train-model`) take the same lock, and **so does the
service while it serves a model on CUDA** (`src/api/main.py`, the serving
lifecycle: decided by the resolved device, held from before a candidate is
read until inference is stopped, described as `SERVING_JOB_TYPE` with how to
stop it and no path). **Applying a saved change of the data locations takes
it too**, without waiting and only for the instant of its write
(`src/utils/settings_store.py`, UI-06): every lock the old values name, so the
workspaces folder never changes under a job that holds one. A busy lock is
refused, naming its holder; nothing is queued. **A program entry takes it**, in its `main`, before it reads its
inputs or writes anything (the service: its load, before any candidate); the
production code it calls takes none (`train()`, measure_scorer's run,
`build_pipeline`), so a caller that trains, measures or builds a pipeline
through that code in its own process is not a managed job and excludes nothing
unless its own entry takes the lock. The deployment probe's in-process
training probes are such callers: they take no lock, so its acceptance is run
while no managed GPU job runs.

**Where it is.** **The workspaces root is the lock's one name**:
`.shepherd-gpu.lock` directly under the workspaces root in effect
(`SHEPHERD_WORKSPACES_ROOT`, else the saved workspaces folder, since
2026-11-16), so two workspaces share one lock and every process that names the
deployment's root takes the same file; no other setting names a lock. The rule
is the server settings' (`server_settings.gpu_lock_location`). A saved root
changes only while nothing holds the old lock, and a taker reads the location
again once it holds the lock (`take_gpu_lock`). **With no root set the lock
is not configured and every managed job is refused** (review of 8242b47,
P2-4): a formal CLI exits before it reads anything and the runner refuses a
start, each saying how to configure it; nothing runs without excluding the
others. A root that is set but refused (relative, or missing) refuses every
job too, never replaced by a default. What one rule cannot settle: a process
whose environment names another root takes another file.

**What the lock is.** An exclusive, non-blocking `fcntl.flock` on the lock file
on POSIX; `msvcrt.locking` on the file's first byte on Windows (untested there,
like the rest of the backend; nothing here imports a POSIX-only module on
Windows). The holder keeps it for its whole working life and gives it back
when it ends normally or by an exception (`release`); when it cannot (SIGTERM,
SIGKILL, `os._exit`), the kernel releases it once the last descriptor of that
open file closes. Nothing has to be cleaned up for the next job to start. The
platform primitives are the shared ones of `src/utils/file_lock.py` (K8-6r.1),
which the ledger and report store locks use too.

**The holder's description** (`<lock file>.json`: job type, command, pid, host,
start time) is written after the lock is taken and removed before it is
released, for the "held by" message. It is descriptive only: the lock is the
flock, never the file's content. A description left behind by a killed holder
is removed by the next one as soon as it holds the lock, before it describes
itself; a description whose process has exited is never named as the holder.

**The limits, stated rather than hidden:**
- **Cooperative.** A GPU process that does not take the lock is not stopped by
  it. The service takes it for CUDA inference only: serving on the CPU takes
  no lock and checks no job slot, and an in-process build (the probe's) takes
  none. There is no inference scheduling: a job is refused while inference
  holds the lock, and inference is stopped by an operator, never unloaded for
  a job.
- **Inherited descriptors.** The descriptor is close-on-exec, so a program the
  holder starts (`subprocess`, any `exec`) does not keep the lock. A process
  forked without exec (a worker pool under the `fork` start method, say)
  shares the open file: a holder that ends normally releases the lock for it
  too, but a holder that is killed or exits without releasing (`os._exit`)
  leaves the lock with that child until it exits; the message then says the
  recorded holder has exited. A job the runner starts leads its own process
  group, which a stop's SIGTERM and SIGKILL reach whole and which the runner
  ends before it frees the slot (`training_manager`). A training CLI
  (`train_model.py`, `setup_demo.py --train-model`) forks no workers: its
  stage samplers draw batches in the main process, so ending its main
  process, by any signal, releases the lock; `kill -TERM -- -<pid>` ends the
  whole group when the CLI leads one (a job of an interactive shell).
  `measure_scorer.py` forks no workers either.
- **Local machine.** The lock file, so the workspaces root, belongs on a local
  filesystem; the liveness hint in the message is only given for a holder on
  this host.

Module: src/utils/gpu_lock.py
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import server_settings
from src.config.deployment_settings import KEY_WORKSPACES_ROOT
from src.config.system_refusals import OPEN_FILES, OTHER_CAUSE, TOO_MANY_OPEN_FILES
from src.utils.command_text import shell_word
from src.utils.file_lock import open_lock_file as _open_lock_file
from src.utils.file_lock import try_lock as _try_lock
from src.utils.file_lock import unlock as _unlock
from src.utils.file_modes import publish_bytes

logger = logging.getLogger(__name__)

#: The one workspace root, the lock's one name: the lock is directly under it.
WORKSPACES_ROOT_ENV = server_settings.ENV_WORKSPACES_ROOT
LOCK_FILE_NAME = server_settings.GPU_LOCK_FILE_NAME
HOLDER_SUFFIX = ".json"

#: The job type the service's CUDA inference describes itself with while it
#: holds the lock (`src/api/main.py`, `AppState`), which the job runner's
#: refusal reads to name it as this service's inference.
SERVING_JOB_TYPE = "inference"
#: How an operator frees the GPU from it: words its description and every
#: refusal that names it carry. No path: the dashboard's GPU chip shows a
#: holder's description to every request.
STOP_INFERENCE = "stop inference first with POST /api/v1/pipeline/stop (an operator control)"
#: The serving holder's command, as its description records it.
SERVING_COMMAND = f"the SHEPHERD service's CUDA inference: {STOP_INFERENCE}"

#: The system's refusals that say the server has too many files open
#: (`TOO_MANY_OPEN_FILES`: EMFILE, ENFILE) are the one classifier's
#: (`src.config.system_refusals`, since BACKLOG 120 below this module, so the
#: saved settings file's read says them too). A start that meets one, at the
#: lock's check (`lock_state`) or at its process
#: (`training_manager.start_failure_words`), says so in one set of words.
#: `lock_state`'s `refused_by_system`: the system refused the lock's check saying
#: the server has too many open files (`OPEN_FILES`), or for any other cause
#: (`OTHER_CAUSE`), or refused the saved settings file's read that names the lock,
#: in that read's class (`PERMISSION` too). A caller tells the class by it, never
#: by the words.

#: How long a taker keeps trying before it refuses: long enough to step over
#: the runner's instant check, a holder that has just let go, or the forked
#: workers of a job that has just ended; short enough that nothing waits for a
#: running job (a busy lock is refused, never queued). The description read
#: then is the one the refusal names, whatever it says, since only the flock
#: decides.
GRACE_SECONDS = 1.0
_RETRY_SECONDS = 0.05
#: How many times `take_gpu_lock` follows a location that changed while it
#: was taken (an apply of a saved workspaces folder) before it refuses.
_LOCATION_TRIES = 3


class GpuLockBusy(OSError):
    """Another process holds the GPU lock. An `OSError`, so a CLI's program
    entry prints it as a refusal before anything was written."""

    def __init__(self, path: Path, holder: str) -> None:
        super().__init__(
            f"the GPU lock {path} is held by {holder}. One managed GPU job runs at a "
            "time: wait for it to end, or stop it where it was started."
        )
        self.path = path
        self.holder = holder


class GpuLockMisconfigured(ValueError):
    """No usable lock file: the workspaces root is set but refused, or not set
    (`GpuLockNotConfigured`). Refused rather than replaced by a default or run
    unlocked, so no managed job runs without excluding the others.
    `refused_by_system`: the root is not known because the system refused the
    read of the saved settings file that holds it, by the read's class
    (`server_settings.Setting.refused_by_system`; BACKLOG 120), else None."""

    def __init__(self, message: str = "", *, refused_by_system: str | None = None) -> None:
        super().__init__(message)
        self.refused_by_system = refused_by_system


class GpuLockNotConfigured(GpuLockMisconfigured):
    """The workspaces root, the lock's one name, is not set (review of
    8242b47, P2-4): every managed job is refused until it is."""


class GpuLockKeptApart(GpuLockMisconfigured):
    """**The lock's place overlaps a folder the workspaces folder is kept apart
    from** (the write rule, 2026-12-16; the owner's decision D2): a workspaces
    folder in effect that is, holds or lies in the source files or transfer
    folder set. The lock file is not made there, so every managed GPU job and
    CUDA inference are refused until the folders are corrected in Settings ›
    Data locations. `other` is the data location it overlaps, for words that
    name no path (`src.api.main`'s CUDA refusal)."""

    def __init__(self, message: str, *, other: str) -> None:
        super().__init__(message)
        self.other = other


# ---------------------------------------------------------------------------
# Where the lock is
# ---------------------------------------------------------------------------
def lock_location(environ: Mapping[str, str] | None = None) -> Path:
    """The lock file under the workspaces root in effect (the environment's
    `SHEPHERD_WORKSPACES_ROOT`, else the saved workspaces folder), read at
    each call through the server settings' one rule
    (`server_settings.gpu_lock_location`).

    Raises:
        GpuLockNotConfigured: no workspaces root is set (the setting's `unset`).
        GpuLockMisconfigured: the root is set but is not an absolute path,
            names a directory that does not exist, or names a path this
            account cannot check.
    """
    setting = server_settings.gpu_lock_location(environ)
    if setting.value is None:
        if setting.unset:
            raise GpuLockNotConfigured(setting.problem)
        raise GpuLockMisconfigured(setting.problem, refused_by_system=setting.refused_by_system)
    return setting.value


def _lock_place_apart(path: Path, environ: Mapping[str, str] | None) -> None:
    """**The write rule for the lock file** (2026-12-16;
    `server_settings.write_apart`): `path`, the lock under the workspaces folder in
    effect, is written only where Settings would allow that folder, before it is
    opened, so no lock file is made in a transfer or source files folder.

    Raises:
        GpuLockKeptApart: it overlaps a folder the workspaces folder is kept
            apart from, in the write rule's words.
        GpuLockMisconfigured: a folder it is compared with would come from the
            saved settings file, which cannot be read (`server_settings.
            ApartNotKnown`; BACKLOG 120, fix round 1, F1), with the read's class
            (`refused_by_system`): its place cannot be checked, so it is not made."""
    try:
        server_settings.write_apart(KEY_WORKSPACES_ROOT, path, what="The GPU lock",
                                    environ=environ)
    except server_settings.KeptApart as exc:
        raise GpuLockKeptApart(str(exc), other=exc.other) from None
    except server_settings.ApartNotKnown as exc:
        raise GpuLockMisconfigured(str(exc), refused_by_system=exc.refused_by_system) from None


def place_refused(path: Path, environ: Mapping[str, str] | None = None) -> bool:
    """**Whether the write rule refuses the lock file `path`** (`_lock_place_apart`):
    for Settings' Apply (`settings_store.apply_saved`), which takes the lock files
    of the folders in use itself, never through `take_gpu_lock`. Such a file is
    probed there, never made (fix round 1 of the write rule, F3): no GPU taker of
    this configuration can take it, and one that exists already is still waited
    for.

    Raises:
        GpuLockMisconfigured: whether it is kept apart cannot be told (a folder
            it is compared with would come from the saved settings file, which
            cannot be read: `_lock_place_apart`), so the caller refuses (BACKLOG
            120, fix round 2, G3): it was taken as refused, so Apply only probed
            the old lock and applied a new workspaces folder without excluding
            the GPU jobs under the old one."""
    try:
        _lock_place_apart(path, environ)
    except GpuLockKeptApart:
        return True
    return False


def lock_place(environ: Mapping[str, str] | None = None) -> server_settings.Setting:
    """**Where the GPU lock is, and whether a taker may make it there**: the one
    rule `lock_state` (the job runner, the GPU chip, the probe) and the data
    locations' view (`src.utils.deployment_view`: Settings, ``GET
    /api/v1/settings/deployment``, ``show``) read the lock's place by (BACKLOG 120,
    fix round 2, G2): the location (`lock_location`), then the write rule for
    the lock file (`_lock_place_apart`), as a `server_settings.Setting` of the
    workspaces root's variable. A lock not configured is `unset`; a root
    refused, a place kept apart or not known to be apart is the problem in its
    rule's words, with no value and the class of the system's refusal
    (`refused_by_system`) when the saved settings file's read was refused; a
    check the system refused that those do not wrap is `_refused_check`'s, as
    `lock_state` said it. Until then the view read the location only, and said a
    lock every GPU start refused configured, with no problem. Reads the settings
    only; opens no lock file; never raises an `OSError`."""
    try:
        path = lock_location(environ)
        _lock_place_apart(path, environ)
    except GpuLockNotConfigured as exc:
        return server_settings.Setting(WORKSPACES_ROOT_ENV, None, str(exc), unset=True)
    except GpuLockMisconfigured as exc:  # refused, kept apart, or not known to be apart
        return server_settings.Setting(WORKSPACES_ROOT_ENV, None, str(exc),
                                       refused_by_system=exc.refused_by_system)
    except OSError as exc:  # a check `lock_location` does not wrap: still a refusal
        refused = _refused_check("the GPU lock's location", exc)
        return server_settings.Setting(WORKSPACES_ROOT_ENV, None, refused["problem"],
                                       refused_by_system=refused["refused_by_system"])
    return server_settings.Setting(WORKSPACES_ROOT_ENV, path)


def holder_path(lock_path: Path) -> Path:
    """The holder's description, next to the lock file."""
    return lock_path.with_name(lock_path.name + HOLDER_SUFFIX)


# ---------------------------------------------------------------------------
# Who holds it (descriptive only)
# ---------------------------------------------------------------------------
def read_holder(lock_path: Path) -> dict[str, Any] | None:
    """The holder's own description, or None when there is none or it cannot be
    read. Never a reason to take or refuse the lock: only the flock decides."""
    try:
        data = json.loads(holder_path(lock_path).read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _holder_alive(holder: Mapping[str, Any]) -> bool | None:
    """Whether the recorded pid still runs, where that can be told: on POSIX, for
    a holder on this host. None otherwise. On Windows `os.kill(pid, 0)` would
    terminate the process, so it is never called there."""
    if sys.platform == "win32" or holder.get("host") != socket.gethostname():
        return None
    pid = holder.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def describe_holder(holder: Mapping[str, Any] | None) -> str:
    """Who holds the lock, in words, from its description when there is one.

    **A description whose process has exited never names the holder.** It was
    left by a holder that ended without removing it (one that was killed, say);
    the lock is then held by a process that inherited that holder's descriptor,
    or by a new holder that has not removed the description yet (it does as
    soon as it holds the lock) or could not (an account that may not write the
    directory). Which one cannot be told from here, so the words say both."""
    if holder is None:
        return ("a process that has not described itself (a holder that is just starting or "
                "could not write its description, or a process that inherited the lock's "
                "descriptor from one that has ended)")
    job = holder.get("job_type") or "unnamed"
    parts = [str(holder.get("command") or "unknown command")]
    if holder.get("pid") is not None:
        parts.append(f"pid {holder.get('pid')}"
                     + (f" on {holder.get('host')}" if holder.get("host") else ""))
    if holder.get("started_at"):
        parts.append(f"since {holder.get('started_at')}")
    article = "an" if str(job)[:1].lower() in "aeiou" else "a"
    text = f"{article} {job} job ({', '.join(parts)}, as it described itself)"
    if _holder_alive(holder) is False:
        return ("a process other than the one its description names. The description "
                f"names {text}, which has exited; the lock is held by a process that "
                "inherited its descriptor, or by a new holder that has not described "
                "itself (yet, or because it could not)")
    return text


# ---------------------------------------------------------------------------
# The lock itself
# ---------------------------------------------------------------------------
class GpuLock(AbstractContextManager):
    """The deployment's GPU lock as one process holds it.

    `acquire` takes it or raises `GpuLockBusy`; `release` (or leaving the
    `with` block) gives it back. The process ending releases it too.
    """

    def __init__(self, path: Path, *, job_type: str, command: str) -> None:
        self.path = Path(path)
        self.job_type = job_type
        self.command = command
        self._fd: int | None = None
        self._pid: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def acquire(self, grace: float = GRACE_SECONDS) -> GpuLock:
        """Take the lock, trying for `grace` seconds, or refuse naming the
        holder as its description has it."""
        if self._fd is not None:
            return self
        try:
            fd = _open_lock_file(self.path)
        except OSError as exc:
            raise OSError(f"the GPU lock {self.path} cannot be opened ({exc}).") from exc
        try:
            deadline = time.monotonic() + grace
            while not self._try(fd):
                if time.monotonic() >= deadline:
                    raise GpuLockBusy(self.path, describe_holder(read_holder(self.path)))
                time.sleep(_RETRY_SECONDS)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._pid = os.getpid()
        self._describe()
        return self

    def _try(self, fd: int) -> bool:
        try:
            return _try_lock(fd)
        except OSError as exc:
            raise OSError(f"the GPU lock {self.path} cannot be taken ({exc}).") from exc

    def _describe(self) -> None:
        """Describe this holder in `<lock file>.json`. Any description already
        there is a previous holder's (this process holds the lock now), left by
        one that ended without removing it (a killed one): it is removed first,
        so it is never read as this holder's, even when this one cannot write
        its own."""
        try:
            holder_path(self.path).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("GPU lock %s: a previous holder's description %s could not be "
                           "removed (%s).", self.path, holder_path(self.path), exc)
        record = {
            "job_type": self.job_type,
            "command": self.command,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": f"Descriptive only: the lock is the flock on {self.path.name}, "
                    "not this file's content.",
        }
        try:
            publish_bytes(holder_path(self.path),
                          (json.dumps(record, indent=2) + "\n").encode("utf-8"))
        except OSError as exc:
            logger.warning("GPU lock %s is held, but its description could not be written "
                           "(%s); a refused job will not see who holds it.", self.path, exc)

    def release(self) -> None:
        """Give the lock back: the description first (only this process's own),
        then the lock. Safe to call twice. The unlock is on the open file, which
        a child forked without exec shares, so after it that child does not keep
        the lock either.

        **Only in the process that took it.** A process forked from the holder
        shares its open file, and an unlock there would release the holder's
        lock; it only closes its own descriptor."""
        fd, self._fd = self._fd, None
        if fd is None:
            return
        if self._pid != os.getpid():
            os.close(fd)
            return
        try:
            holder = read_holder(self.path)
            if holder is not None and holder.get("pid") == os.getpid():
                holder_path(self.path).unlink(missing_ok=True)
        except OSError:
            pass
        try:
            _unlock(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __exit__(self, *exc_info: Any) -> None:
        self.release()


def _held(path: Path) -> bool:
    """Whether someone holds the lock at this instant.

    Opens the file read-only and creates nothing; takes the lock for an instant
    and gives it back when it is free. A taker that meets that instant tries
    again (`GRACE_SECONDS`) instead of being refused.

    Raises:
        OSError: the lock file exists but cannot be opened or locked.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    os.set_inheritable(fd, False)
    try:
        if _try_lock(fd):
            _unlock(fd)
            return False
        return True
    finally:
        os.close(fd)


def probe(path: Path) -> str | None:
    """None when nobody holds the lock at this instant, else who holds it
    (`describe_holder`). Raises `OSError` as `_held` does."""
    return describe_holder(read_holder(path)) if _held(path) else None


def take_gpu_lock(job_type: str, command: str, *, log: logging.Logger | None = None,
                  environ: Mapping[str, str] | None = None) -> GpuLock:
    """The lock for a CLI's run, or the service's CUDA inference, taken now: a
    `GpuLock`, a context manager that releases it.

    **Never a run without it** (review of 8242b47, P2-4): with the lock not
    configured, or a setting unusable, this raises before anything is read.

    **The location is read again once the lock is held** (UI-06): a saved
    workspaces folder changes only while its apply holds the old lock
    (`settings_store.apply_saved`), so a taker that read the old location just
    before an apply, and took the old lock just after it, finds the new
    location here, gives the old lock back and takes the new one. It never
    runs under a lock no other process takes any more.

    **The lock's place is kept apart as its folder is** (the write rule,
    2026-12-16): a lock under a workspaces folder that overlaps the source files
    or transfer folder set is refused before the file is opened
    (`GpuLockKeptApart`), each time the location is read.

    Raises:
        GpuLockBusy: another process holds it.
        GpuLockNotConfigured: no workspaces root is set.
        GpuLockKeptApart: the lock's place overlaps a folder the workspaces
            folder is kept apart from; no lock file was made.
        GpuLockMisconfigured: the workspaces root is set but unusable, or its
            location kept changing while it was taken, or a folder its place
            is compared with is not known (`_lock_place_apart`).
        OSError: the lock file cannot be opened or locked.
    """
    log = log or logger
    for _ in range(_LOCATION_TRIES):
        path = lock_location(environ)
        _lock_place_apart(path, environ)
        lock = GpuLock(path, job_type=job_type, command=command).acquire()
        try:
            still = lock_location(environ)
        except BaseException:
            lock.release()
            raise
        if still == path:
            log.info("GPU lock %s held until this run ends.", path)
            return lock
        lock.release()
        log.info("GPU lock %s: the workspaces folder changed to the one of %s while it was "
                 "taken; taking that one.", path, still)
    raise GpuLockMisconfigured(
        f"the GPU lock's location changed {_LOCATION_TRIES} times while it was taken (the "
        "workspaces folder was being changed); nothing was run. Try again.")


def lock_state(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The lock as a status shows it, read now: **the one place where the
    location and the probe become a status** (root-cause review, P24-S3); the
    job runner's start check and status, the dashboard's GPU chip and the
    probe read this.

    `configured`, `path`, who holds it at this instant (`held_by`,
    `describe_holder`'s words, None when free) with the holder's own
    description record (`holder`, None when free or not described) and
    whether its process still runs (`holder_alive`: True, False, or None when
    that cannot be told), and `problem` when it is not configured or cannot be
    used or checked, in which case every job is refused rather than started
    unlocked; `unset` says the problem is that no workspaces root is set (the
    setting's own `unset`, never its words). A lock whose place overlaps a folder
    the workspaces folder is kept apart from is such a problem (the write rule,
    2026-12-16; `GpuLockKeptApart`), so the runner refuses every GPU start and
    the dashboard's chip says why. `refused_by_system` says the problem is the
    system's refusal of a check (`OPEN_FILES`, `OTHER_CAUSE`; `_refused_check`),
    None otherwise. **A location not known because the system refused the read
    of the saved settings file** (the workspaces folder saved in Settings;
    BACKLOG 120, the probe of `db264a3a`, N4) is such a check too, logged where
    that read is caught (`deployment_settings`), with the read's class here:
    too many open files or another cause, so a GPU start says the words of a
    start the server could not make, or a permission refusal (`PERMISSION`),
    whose start says the location's own words, which name the file and who
    corrects its permissions. Every class is a lock not checked, for every
    viewer (`server_settings.gpu_lock_lead`; fix round 2, G5: a permission
    refusal was given no class here, so the chip led "cannot be used" above a
    problem that said "cannot be checked"). The location and its place are
    `lock_place`'s, the rule the data locations' view reads too."""
    state: dict[str, Any] = {"configured": False, "path": None, "held_by": None,
                             "holder": None, "holder_alive": None, "problem": None,
                             "unset": False, "refused_by_system": None}
    place = lock_place(environ)
    if place.value is None:
        if place.unset:
            return {**state, "problem": place.problem, "unset": True}
        return {**state, "problem": place.problem, "refused_by_system": place.refused_by_system}
    path = place.value
    state.update(configured=True, path=str(path))
    try:
        held = _held(path)
    except OSError as exc:
        return {**state, **_refused_check(f"the GPU lock {path}", exc)}
    if held:
        holder = read_holder(path)
        state.update(held_by=describe_holder(holder), holder=holder,
                     holder_alive=_holder_alive(holder) if holder is not None else None)
    return state


def _refused_check(what: str, exc: OSError) -> dict[str, Any]:
    """**`lock_state`'s problem when the system refuses a check of the lock**
    (an OSError opening the lock file, or a location check `lock_location`
    does not wrap): the cause's class in our words and the next step, as a start
    the server could not make says them, never the exception's text, which can
    name a path or a limit (the WebUI skill's §9b); that is written to the
    service log here, where it is caught. With no descriptor free, this check is
    the first step of every GPU start that fails (BACKLOG 117, R2 fix round 2,
    N1: it said "the GPU lock <path> cannot be checked ([Errno 24] Too many open
    files: '<path>')" in every refusal, the status and the GPU chip, and nothing
    was logged). `refused_by_system` gives a caller the class."""
    logger.warning("%s cannot be checked: %s", what[:1].upper() + what[1:], exc)
    if exc.errno in TOO_MANY_OPEN_FILES:
        return {"problem": f"{what} cannot be checked because the server has too many open "
                           "files. Ask the administrator to check the open-file limit, then "
                           "try again.",
                "refused_by_system": OPEN_FILES}
    return {"problem": f"{what} cannot be checked. Ask the administrator to check the service "
                       "log for the cause, then try again.",
            "refused_by_system": OTHER_CAUSE}


def training_step_lines(workspace: Path, environ: Mapping[str, str] | None = None) -> list[str]:
    """**A training step's GPU lock, as a command prints it** before the
    command it names (`setup_demo.py`, `build_knowledge_graph.py`): the lock's
    one rule answering for this shell (`lock_state`; root-cause review,
    INT-3), so no copied hint drifts from it. The lock the training takes and
    where its folder was chosen; or why it is refused, in the rule's own words.
    With no folder chosen, Settings › Data locations first (this account's
    commands read the folder saved there), the variable only as the one-shell
    alternative, with this workspace's parent as the example (T06). Comment
    lines, then that alternative as a command; two-space indent."""
    import textwrap

    state = lock_state(environ)
    if state["configured"]:
        source = server_settings.workspaces_root(environ).source
        where = (f"saved in {server_settings.DATA_LOCATIONS}"
                 if source == server_settings.SOURCE_SAVED
                 else f"set by {WORKSPACES_ROOT_ENV} here")
        said = [f"In this shell it takes the GPU lock {state['path']}, in the workspaces "
                f"folder {where}: the one the service's jobs take when it uses the same folder "
                "(deployment guide §4.11)."]
    else:
        said = [f"Refused in this shell until the GPU lock is configured: {state['problem']}"]
    root = Path(workspace).resolve().parent
    if state["unset"]:
        said.append(f"This workspace's parent, {root}, is one such folder: choose it in "
                    f"{server_settings.DATA_LOCATIONS} (this account's commands read it too), or "
                    "set it for this shell only:")
    lines = [f"  # {line}" for text in said
             for line in textwrap.wrap(text, 86, break_long_words=False, break_on_hyphens=False)]
    if state["unset"]:
        # One argument however the folder is named (B5, 2026-12-15): cmd's
        # quoted `set`, or the POSIX shell's quoting (`command_text.shell_word`).
        lines.append(f'  set "{WORKSPACES_ROOT_ENV}={root}"' if sys.platform == "win32"
                     else f"  export {WORKSPACES_ROOT_ENV}={shell_word(root, windows=False)}")
    return lines


def held_by_inference(state: Mapping[str, Any], pid: int | None = None) -> bool:
    """Whether the lock, as `lock_state` read it, is held by the CUDA
    inference of process `pid` (this process when None: **this service's
    inference**): held now, and its holder's description says
    `SERVING_JOB_TYPE` and that pid. **The one rule** the job runner's refusal
    (`TrainingManager._slot_refusal_locked`), the dashboard's GPU chip and the
    deployment probe name that holder by. Words only, as the description is:
    the flock decides. A description naming a running process (this one, by
    default) is a live holder's, so nothing else is asked of it."""
    holder = state.get("holder")
    wanted = os.getpid() if pid is None else pid
    return (bool(state.get("held_by")) and isinstance(holder, Mapping)
            and holder.get("job_type") == SERVING_JOB_TYPE and holder.get("pid") == wanted)


__all__ = [
    "GpuLock",
    "GpuLockBusy",
    "GpuLockKeptApart",
    "GpuLockMisconfigured",
    "GpuLockNotConfigured",
    "HOLDER_SUFFIX",
    "LOCK_FILE_NAME",
    "GRACE_SECONDS",
    "SERVING_COMMAND",
    "SERVING_JOB_TYPE",
    "STOP_INFERENCE",
    "WORKSPACES_ROOT_ENV",
    "describe_holder",
    "held_by_inference",
    "holder_path",
    "lock_location",
    "lock_place",
    "lock_state",
    "place_refused",
    "probe",
    "read_holder",
    "take_gpu_lock",
    "training_step_lines",
]
