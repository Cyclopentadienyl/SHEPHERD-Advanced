"""
Writing the saved deployment settings: save, apply, replace an unreadable file
==============================================================================
UI-06 (the owner's decision of 2026-11-16). The file and its reading are
`src/config/deployment_settings.py`'s; which value is in effect is
`src/config/server_settings.py`'s (an explicit environment variable wins over
the file). Every write is here, and each one:

- takes **the file's lock** first (`deployment.json.lock` beside it, an
  exclusive `src.utils.file_lock` lock), so two pages saving at once cannot
  interleave, and reads the file again under it, never from the cache;
  a lock the system refuses to open is said as that stage, by its class and
  next step (`src.config.system_refusals`), and so are a write and a rename
  it refuses, never the system's text, the exception logged where it is
  caught (N3, BACKLOG 122; it said "… cannot be written ([Errno 24] …:
  '….lock')" for the lock's open);
- writes the whole file with **the one atomic writer**
  (`src.config.atomic_json.write_json_atomic`: a staged file, fsync,
  ``os.replace``, the directory flushed; the file 0600, a directory it
  creates 0700);
- **never overwrites a file that cannot be read**: a save or an apply is
  refused while it is unreadable, and `replace_unreadable` first renames it to
  ``deployment.json.unreadable-<UTC stamp>``, kept, and says so. A file that
  cannot be opened (a permission or I/O error) is never renamed: it is fixed
  where it is.

**Save** (`save`) writes the Settings page's choice as the file's `saved`
values, after checking each value by the rule its setting is read by: a data
location by `server_settings.check_data_location` (the source files folder
kept apart from the workspaces folder and the registry, and the transfer
folder from those three and the import folder, `KEPT_APART`, checked
under the file's lock against what is saved, applied and set at start), the
source URLs by `kg_sources.normalise_source_urls`. One refused value refuses
the whole save, with a reason per field. It changes nothing in use.

**Apply** (`apply_saved`) is the one step that changes what the deployment
uses: `applied = saved`, **key by key**. Each key waits for what could be
using its old value (`APPLY_GATES`): a GPU job and a data job of this
service's runner (``"gpu"``, ``"data"``: asked of the caller's `busy`, which
it answers under the runner's lock, `src/api/services/data_locations.py`;
this module does not import the API), and **every GPU lock the old values
name** (``"gpu_locks"``: the lock in effect for this process, and the one
under the old applied workspaces folder), which it takes, without waiting,
and holds while it writes. A job of a command started by hand holds one; so
does this service's CUDA inference (a second open file in the same process is
refused by the lock too). A key whose gate is busy stays pending, with its own
reason (`ApplyOutcome.pending_reasons`); the others are applied. A source URL
waits for nothing: the next job snapshots it. A taker that read the old
location just before re-checks it once it holds the lock
(`gpu_lock.take_gpu_lock`), so it never runs under an old lock after an apply.
*History: until the Datasets round (2026-11-29) an apply was all or nothing
over every pending key, gated by the GPU slot alone, and a save from one row
applied every other row's pending change too.*

**A location the applying process's own start-up setting sets to another
value is held back** (`held_back`; T03 review, 2026-11-16): its applied value
stays as it was and the change stays pending, applied by a start without that
setting. The service does not use the file's value for it, so applying it
would change only what every other process reads -- a workspaces folder
applied so would give a command run by hand another GPU lock than the
service's job, both held at once. A saved value equal to the start-up
setting is applied as usual: every process then reads the same folder.

Module: src/utils/settings_store.py
"""
from __future__ import annotations

import logging
import os
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from src.config import deployment_settings, kg_sources, server_settings, system_refusals
from src.config.atomic_json import ensure_directory, write_json_atomic
from src.config.deployment_settings import (
    KEY_INTAKE_DIR,
    KEY_REGISTRY,
    KEY_SOURCE_URLS,
    KEY_SOURCES_DIR,
    KEY_TRAINING_EVIDENCE_DIRS,
    KEY_TRANSFER_DIR,
    KEY_WORKSPACES_ROOT,
    KEYS,
    SETTING_KEYS,
)
from src.utils.file_lock import FileLockBusy, exclusive_lock
from src.utils.gpu_lock import GpuLock, GpuLockBusy, GpuLockMisconfigured, place_refused, probe

logger = logging.getLogger(__name__)

#: How long a write waits for another writer of the file before it refuses.
WRITE_GRACE_SECONDS = 5.0
#: How the GPU lock describes an apply while it holds it, for an instant.
APPLY_JOB_TYPE = "settings"
APPLY_COMMAND = "Settings › Data locations applying a saved change"
#: The words a pending change ends with, wherever it is said.
APPLIES_LATER = "the change applies when it ends: press Apply then, or it applies at the next start"
#: A pending change nothing holds back: Apply would apply it now.
APPLY_NOW = "press Apply, or it applies at the next start"

#: **What each key waits for before its saved value is applied** (key ->
#: resources that must be idle): ``"gpu"`` and ``"data"``, this service's
#: runner's two slots (asked of the caller's `busy`), and ``"gpu_locks"``,
#: every GPU lock the old values name, taken here (`_old_lock_files`). The
#: existing keys keep every check they had; the workspaces folder also waits
#: for a data job (a build writes into it), the source files folder for a data
#: job only, and a source URL for nothing: the next job snapshots it. The
#: registry also waits while a version is imported into it (``"imports"``, asked
#: of the caller's `busy` too: `data_locations` answers it,
#: `src.api.services.registry_imports.import_reason`; 2026-12-01, the review of
#: `88bbccd`'s job-start lane, JS-1). Until 2026-12-02 that hold was the browser
#: receiver's ``"uploads"`` gate (added 2026-11-29), on the source files folder and
#: the registry alike; the owner's rule of 2026-12-01 retired the receiver, and
#: the hold is now the registry's only.
#: The transfer folder waits for a data job (the package round, 2026-12-01, D.5): a
#: package export writes into it and an import reads from it, both data jobs.
#: The registry waits for a data job too (`docs/working/packages/SPEC.md` I.3.8,
#: lane Q5, 2026-12-02): a package import that adds test results stages them in
#: ``<registry>/.incoming/<job_id>`` and renames them into it, and an export with
#: its test results reads it, both for minutes; it waits for any data job (a build
#: or a source download too), a little more waiting than needed and simpler than a
#: runner answer for one job kind (I.9 risk 8). Its ``"imports"`` gate stays the
#: service's own version import into it.
APPLY_GATES: Mapping[str, Tuple[str, ...]] = {
    KEY_WORKSPACES_ROOT: ("gpu", "gpu_locks", "data"),
    KEY_REGISTRY: ("gpu", "gpu_locks", "imports", "data"),
    KEY_INTAKE_DIR: ("gpu", "gpu_locks"),
    KEY_TRAINING_EVIDENCE_DIRS: ("gpu", "gpu_locks"),
    KEY_SOURCES_DIR: ("data",),
    KEY_TRANSFER_DIR: ("data",),
    KEY_SOURCE_URLS: (),
}
#: The gate this module checks itself; every other one is the caller's `busy`.
GPU_LOCKS = "gpu_locks"
#: The words a change held back by a start-up setting ends with (`held_back`).
APPLIES_WITHOUT_OVERRIDE = "the saved value applies at a start without that setting"

__all__ = [
    "APPLIES_LATER",
    "APPLIES_WITHOUT_OVERRIDE",
    "APPLY_GATES",
    "APPLY_NOW",
    "ApplyOutcome",
    "RepairOutcome",
    "SaveOutcome",
    "WRITE_GRACE_SECONDS",
    "apply_saved",
    "held_back",
    "held_back_words",
    "lock_busy_words",
    "lock_refusal",
    "lock_unchecked_words",
    "replace_unreadable",
    "save",
    "waits_for",
]


class SaveOutcome(NamedTuple):
    """What a save did. `saved`: the file now holds the values as `saved`.
    `refusals`: the reason per key when a value was refused (nothing saved).
    `message`: one sentence for the page."""

    saved: bool
    message: str
    refusals: Mapping[str, str] = {}


class ApplyOutcome(NamedTuple):
    """What an apply did. `applied`: saved values were made the applied ones
    (`applied_keys`). `pending`: a saved change of the keys asked for still
    waits (the reason is `message`, one sentence; each key's own is
    `pending_reasons`, a clause); both are true when some were applied and
    others wait. The first three fields keep their meaning for every caller
    (the startup apply, the route); a Data locations row's Save reads its
    own key in the last two (`src.webui.components.data_locations`)."""

    applied: bool
    pending: bool
    message: str
    applied_keys: Tuple[str, ...] = ()
    pending_reasons: Mapping[str, str] = {}


class RepairOutcome(NamedTuple):
    """What `replace_unreadable` did: `replaced`, and the copy `kept`."""

    replaced: bool
    message: str
    kept: Optional[Path] = None


def _place(environ: Optional[Mapping[str, str]]) -> "Path | str":
    """The settings file, or why there is no place for one."""
    location = deployment_settings.settings_location(environ)
    if location.path is not None:
        return location.path
    if location.problem:
        return location.problem
    return ("there is no place for the saved settings: none of SHEPHERD_SETTINGS_FILE, "
            "XDG_CONFIG_HOME, HOME or LOCALAPPDATA names one in this environment")


class _LockNotOpenedError(Exception):
    """The settings file's lock could not be opened: the system refused it (making its
    folder, opening or locking the file), said by its class and next step (N3). Not an
    `OSError`, so a write's own failure is never taken for it."""


@contextmanager
def _locked(path: Path):
    """The file's lock, its directory created first (0700) when absent. Another
    writer holding it for the whole grace raises `FileLockBusy`; a lock the system
    refuses to open, `_LockNotOpenedError` in our words, its exception logged here, once
    (N3, BACKLOG 122; the probe of wt/s120, O2)."""
    lock = deployment_settings.lock_path(path)
    with ExitStack() as stack:
        try:
            ensure_directory(path.parent)
            stack.enter_context(exclusive_lock(lock, grace=WRITE_GRACE_SECONDS))
        except FileLockBusy:
            raise
        except OSError as exc:
            said, step = system_refusals.refused_words(exc, system_refusals.OPEN)
            logger.warning("The settings file's lock %s cannot be opened (%s).", lock, said,
                           exc_info=exc)
            raise _LockNotOpenedError(
                f"the settings file's lock {lock} cannot be opened ({said}). {step}") from None
        yield lock


def _refused(place: Path, exc: OSError, verb: str, done: str) -> str:
    """The settings file's `verb` (a write, a rename) the system refused, as a clause:
    "<file> <done> (<class>). <next step>", never the system's text; the exception
    logged here, once (N3, BACKLOG 122)."""
    said, step = system_refusals.refused_words(exc, verb)
    logger.warning("The settings file %s %s (%s).", place, done, said, exc_info=exc)
    return f"{place} {done} ({said}). {step}"


def _refused_save(refusals: Mapping[str, str]) -> SaveOutcome:
    return SaveOutcome(False, "Nothing was saved: " + "; ".join(
        f"{key}: {reason}" for key, reason in refusals.items()), dict(refusals))


def _source_urls_change(value: Any) -> Tuple[Dict[str, Tuple[str, ...]], Tuple[str, ...]]:
    """A save's ``source_urls`` value as the roles it sets (each URL checked,
    `kg_sources.normalise_source_urls`) and the roles it clears (given with no
    URL). None clears every role.

    Raises:
        ValueError: the value or a URL in it is refused, naming the role."""
    if value is None:
        return {}, kg_sources.SOURCE_ROLES
    checked = kg_sources.normalise_source_urls(value)
    cleared = tuple(role for role in kg_sources.SOURCE_ROLES
                    if role in value and role not in checked)
    return checked, cleared


def save(values: Mapping[str, Any], environ: Optional[Mapping[str, str]] = None
         ) -> SaveOutcome:
    """Save `values` (key → value; None or empty clears a key) as the file's
    `saved` values; keys not given keep their saved value. Nothing in use
    changes: `apply_saved` does that.

    **``source_urls`` is saved role by role**: a mapping of roles to URL
    lists replaces those roles' URLs, a role given an empty list is cleared
    (an empty list is never stored), and the roles not given keep theirs, all
    under the file's lock, so two saves of different roles both stand.

    Each value is checked first by the rule its setting is read by (a data
    location by `server_settings.check_data_location`, the source URLs by
    `kg_sources.normalise_source_urls`; each folder in `server_settings.
    KEPT_APART` is kept apart, both ways, from the folders it lists there: the
    source files folder from the workspaces folder and the registry, and since
    2026-12-01 the transfer folder from those three and the import folder,
    each checked under the lock against the values saved, applied and set at
    start, `server_settings.apart_values`), and one refusal refuses the whole
    save, with a reason for each refused key. A file that cannot be read is
    never overwritten: the save is refused, naming it."""
    refusals: Dict[str, str] = {}
    normalised: Dict[str, Any] = {}
    urls: Optional[Tuple[Dict[str, Tuple[str, ...]], Tuple[str, ...]]] = None
    for key, value in values.items():
        if key == KEY_SOURCE_URLS:
            try:
                urls = _source_urls_change(value)
            except ValueError as exc:
                refusals[key] = str(exc)
            continue
        if key not in KEYS:
            refusals[str(key)] = f"{key!r} is not a data location"
            continue
        try:
            server_settings.check_data_location(key, value)
            normalised[key] = deployment_settings.normalise_value(key, value)
        except ValueError as exc:  # DirectoryRefused is a ValueError
            refusals[key] = str(exc)
    if refusals:
        return _refused_save(refusals)
    place = _place(environ)
    if not isinstance(place, Path):
        return SaveOutcome(False, f"Nothing was saved: {place}.")
    try:
        with _locked(place):
            current = deployment_settings.read_file(place)
            if current.problem is not None:
                # A read the system refused says its class's next step (BACKLOG 120): no
                # replacing would correct it.
                return SaveOutcome(False, (
                    f"Nothing was saved: {current.problem}. "
                    + (current.next_step or "Replace the unreadable file first (a copy is "
                                            "kept).")))
            # The folders kept apart, against the file as it is now (under its lock, so a save
            # of the other folder meanwhile cannot slip past this one).
            for key, value in normalised.items():
                if value is None or key not in server_settings.KEPT_APART:
                    continue
                beside = server_settings.apart_values(key, current, environ, values=normalised)
                try:
                    server_settings.check_data_location(key, value, beside=beside)
                except ValueError as exc:
                    refusals[key] = str(exc)
            if refusals:
                return _refused_save(refusals)
            saved = {**current.saved, **normalised}
            if urls is not None:
                roles = {**(current.saved.get(KEY_SOURCE_URLS) or {}), **urls[0]}
                for role in urls[1]:
                    roles.pop(role, None)
                saved[KEY_SOURCE_URLS] = kg_sources.normalise_source_urls(roles) or None
            write_json_atomic(place, deployment_settings.compose(current.document, saved=saved))
    except FileLockBusy as exc:
        return SaveOutcome(False, f"Nothing was saved: {exc}; try again.")
    except _LockNotOpenedError as exc:
        return SaveOutcome(False, f"Nothing was saved: {exc}")
    except OSError as exc:
        return SaveOutcome(False, "Nothing was saved: "
                                  + _refused(place, exc, system_refusals.WRITE, "cannot be written"))
    return SaveOutcome(True, f"Saved in {place}.")


def _old_lock_files(current: deployment_settings.SavedFile,
                    environ: Optional[Mapping[str, str]]) -> List[Path]:
    """Every GPU lock the values in use name: the one in effect for this
    process (`server_settings.gpu_lock_location`), and the one under the old
    applied workspaces folder when it is usable. Sorted, so two takers take
    them in one order."""
    found = set()
    effective = server_settings.gpu_lock_location(environ)
    if effective.value is not None:
        found.add(Path(effective.value))
    old_root = current.applied.get(KEY_WORKSPACES_ROOT)
    if old_root is not None:
        try:
            root, _note = server_settings.check_data_location(KEY_WORKSPACES_ROOT, old_root)
        except ValueError:
            root = None
        if root is not None:
            found.add(root / server_settings.GPU_LOCK_FILE_NAME)
    return sorted(found, key=str)


def _same_value(key: str, one: Any, other: Any) -> bool:
    """Whether two values of `key` name the same folders, compared as paths
    (``/srv/a/`` is ``/srv/a``), with no I/O; None and no folders are one."""
    if key in deployment_settings.LIST_KEYS:
        return [Path(entry) for entry in one or ()] == [Path(entry) for entry in other or ()]
    if one is None or other is None:
        return one is None and other is None
    return Path(one) == Path(other)


def held_back(current: deployment_settings.SavedFile,
              environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The pending keys of `current` that a start-up setting of `environ` (the
    process's when None) sets to a value other than the saved one
    (`server_settings.environment_value`): an apply here keeps their applied
    value (module docstring), in `KEYS` order. A source URL has no start-up
    setting, so it is never held back."""
    held = []
    for key in current.pending:
        if key not in server_settings.SAVED_VARIABLES:
            continue
        here = server_settings.environment_value(key, environ)
        if here is not None and not _same_value(key, here, current.saved.get(key)):
            held.append(key)
    return tuple(held)


def lock_busy_words(path: Any, holder: str) -> str:
    """A GPU lock the old values name, held: the clause an Apply refuses
    with and the view says (`lock_refusal`)."""
    return f"the GPU lock {path} is held by {holder}"


def lock_unchecked_words(path: Any, error: Any) -> str:
    """A GPU lock the old values name that cannot be checked, as a clause."""
    return f"the GPU lock {path} cannot be checked ({error})"


def lock_refusal(current: deployment_settings.SavedFile,
                 environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """**Why an Apply would find a GPU lock busy now**, read without taking
    any: every lock the old values name (`_old_lock_files`, the ones
    `apply_saved` takes), each probed for an instant (`gpu_lock.probe`), in
    Apply's words (`lock_busy_words`, `lock_unchecked_words`); None when each
    is free. The view of the data locations says this (T06): before, it read
    the lock in effect only."""
    for lock_file in _old_lock_files(current, environ):
        try:
            holder = probe(lock_file)
        except OSError as exc:
            return lock_unchecked_words(lock_file, exc)
        if holder is not None:
            return lock_busy_words(lock_file, holder)
    return None


def held_back_words(keys: Any) -> str:
    """Why `keys` (`held_back`) are not applied here, as a clause."""
    names = [server_settings.FIELD_NAMES[key] for key in keys]
    named = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (f"a start-up setting sets {named} for this service, so "
            f"{APPLIES_WITHOUT_OVERRIDE}")


#: A runner's answer to "is this resource busy?" (`apply_saved`'s `busy`): why, or None.
Busy = Callable[[str], Optional[str]]


def _key_name(key: str) -> str:
    """A key as an outcome names it ("the workspaces folder")."""
    return server_settings.FIELD_NAMES.get(key, "the source URLs")


def _names(keys: Iterable[str]) -> str:
    names = [_key_name(key) for key in keys]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def waits_for(key: str, *, busy: Optional[Busy] = None,
              gpu_locks: Optional[Callable[[], Optional[str]]] = None) -> Optional[str]:
    """**Why `key`'s saved value would wait now**, read without acting: its
    first gate (`APPLY_GATES`, in order) that is busy, in Apply's words, as a
    clause; None when none is (or none can be asked). `busy` answers the
    runner's resources (``"gpu"``, ``"data"``) and the registry's ``"imports"``
    (`data_locations`), `gpu_locks` the GPU locks the
    old values name (`lock_refusal`, read once by the caller for every key).
    The one check the view says (`deployment_view`) and Apply makes."""
    for resource in APPLY_GATES.get(key, ()):
        if resource == GPU_LOCKS:
            reason = gpu_locks() if gpu_locks is not None else None
        else:
            reason = busy(resource) if busy is not None else None
        if reason:
            return reason
    return None


def _waiting_words(reasons: Mapping[str, str], held: Tuple[str, ...]) -> str:
    """The pending keys' reasons as one clause: the keys a start-up setting
    holds back as one (`held_back_words`), the others grouped by their reason;
    with more than one reason, each names its keys."""
    groups: Dict[str, List[str]] = {}
    if held:
        groups[held_back_words(held)] = list(held)
    for key, why in reasons.items():
        if key not in held:
            groups.setdefault(why, []).append(key)
    if len(groups) == 1:
        return next(iter(groups))
    return "; ".join(f"{_names(keys)}: {why}" for why, keys in groups.items())


def _applied_noun(keys: Tuple[str, ...]) -> str:
    if all(key in KEYS for key in keys):
        return "data locations"
    if all(key == KEY_SOURCE_URLS for key in keys):
        return "source URLs"
    return "settings"


def _outcome(applied: Tuple[str, ...], reasons: Mapping[str, str],
             held: Tuple[str, ...]) -> ApplyOutcome:
    """What an apply did, in one sentence and key by key."""
    if not applied:
        return ApplyOutcome(False, True, f"Saved, not applied yet: {_waiting_words(reasons, held)}.",
                            (), dict(reasons))
    done = f"Applied: the saved {_applied_noun(applied)} are now in use"
    if not reasons:
        return ApplyOutcome(True, False, f"{done}.", applied, {})
    return ApplyOutcome(True, True, f"{done}, but not all: {_waiting_words(reasons, held)}.",
                        applied, dict(reasons))


def apply_saved(environ: Optional[Mapping[str, str]] = None, *,
                keys: Optional[Iterable[str]] = None,
                busy: Optional[Busy] = None) -> ApplyOutcome:
    """Make the saved values of `keys` (every pending key when None: the
    startup apply and the Apply button) the applied ones, **key by key**: each
    when nothing could be using its old value (`APPLY_GATES`: the runner's
    resources asked of `busy`, the GPU locks the old values name taken here),
    and none a start-up setting of `environ` holds back (`held_back`); a key
    that waits stays pending with its own reason (module docstring). A save
    applies only its own keys (`data_locations.save_and_apply`), so another
    row's pending change stays pending.

    `busy` is the caller's runner answering under its lock
    (`data_locations.apply_saved`, through the runner's `run_with_slots`), so
    a job cannot start between this check and the write; None asks nothing
    of a runner (a process without one). Never raises for a busy lock or an
    unreadable file: the outcome says it.

    **A lock file the write rule refuses is never made** (fix round 1 of the
    write rule, F3; `gpu_lock.place_refused`): one under a workspaces folder
    that overlaps a source files or transfer folder set is probed, not taken.
    Held, the key waits as for any held lock; free or absent, nothing is made
    there, since no GPU job of this configuration can take it (`take_gpu_lock`
    refuses that place), and the Apply goes on, so it can still correct the
    folders. **A lock file whose place cannot be checked** (a folder it is
    compared with would come from the saved file, whose read the system refused
    since Apply's own: `place_refused` raises) refuses the Apply, in that
    refusal's words, the read's class and step, applying nothing (BACKLOG 120,
    fix round 2, G3: it was probed only, and the new folder applied)."""
    place = _place(environ)
    if not isinstance(place, Path):
        return ApplyOutcome(False, False, f"Nothing is saved: {place}.")
    if not place.exists():
        return ApplyOutcome(False, False, "Nothing is saved, so nothing was applied.")
    asked = None if keys is None else frozenset(keys)
    locks: List[GpuLock] = []
    reasons: Dict[str, str] = {}
    held: Tuple[str, ...] = ()
    to_apply: Tuple[str, ...] = ()
    try:
        with _locked(place):
            current = deployment_settings.read_file(place)
            if current.problem is not None:
                return ApplyOutcome(False, False, " ".join(filter(None, (
                    f"Nothing was applied: {current.problem}.", current.next_step))))
            scope = tuple(key for key in current.pending if asked is None or key in asked)
            if not scope:
                return ApplyOutcome(False, False, "The saved settings are the ones in use.")
            held = tuple(key for key in held_back(current, environ) if key in scope)
            reasons.update({key: held_back_words((key,)) for key in held})
            for key in scope:
                why = None if key in reasons else waits_for(key, busy=busy)
                if why:
                    reasons[key] = f"{why}, so {APPLIES_LATER}"
            locked = [key for key in scope
                      if key not in reasons and GPU_LOCKS in APPLY_GATES.get(key, ())]
            if locked:
                why = None
                for lock_file in _old_lock_files(current, environ):
                    try:
                        if place_refused(lock_file, environ):
                            # Never made where the write rule refuses it (fix round
                            # 1, F3): probed instead, so a holder is still waited for.
                            holder = probe(lock_file)
                            if holder is not None:
                                raise GpuLockBusy(lock_file, holder)
                            continue
                        locks.append(GpuLock(lock_file, job_type=APPLY_JOB_TYPE,
                                             command=APPLY_COMMAND).acquire(grace=0))
                    except GpuLockBusy as exc:
                        why = lock_busy_words(exc.path, exc.holder)
                    except GpuLockMisconfigured as exc:
                        # Its place not known: a read of the saved file refused since
                        # this one (BACKLOG 120, fix round 2, G3). Refused, never only
                        # probed, so no GPU job under the old folder starts meanwhile.
                        return ApplyOutcome(False, False, f"Nothing was applied: {exc}")
                    except OSError as exc:
                        why = lock_unchecked_words(lock_file, exc)
                    if why:
                        break
                if why:
                    reasons.update({key: f"{why}, so {APPLIES_LATER}" for key in locked})
            to_apply = tuple(key for key in scope if key not in reasons)
            if to_apply:
                applied = {key: current.saved.get(key) if key in to_apply
                           else current.applied.get(key) for key in SETTING_KEYS}
                write_json_atomic(place, deployment_settings.compose(
                    current.document, applied=applied))
    except FileLockBusy as exc:
        return ApplyOutcome(False, True, f"Saved, not applied yet: {exc}; press Apply again.")
    except _LockNotOpenedError as exc:
        return ApplyOutcome(False, True, f"Saved, not applied yet: {exc}")
    except OSError as exc:
        return ApplyOutcome(False, True, "Saved, not applied yet: " + _refused(
            place, exc, system_refusals.WRITE, "cannot be written"))
    finally:
        for lock in reversed(locks):
            lock.release()
    return _outcome(to_apply, reasons, held)


def _kept_name(path: Path, moment: datetime) -> Path:
    """An unused name for the unreadable file's copy beside it."""
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = path.with_name(f"{path.name}{deployment_settings.UNREADABLE_SUFFIX}{stamp}")
    candidate, number = base, 1
    while candidate.exists() or candidate.is_symlink():
        number += 1
        candidate = base.with_name(f"{base.name}-{number}")
    return candidate


def replace_unreadable(environ: Optional[Mapping[str, str]] = None) -> RepairOutcome:
    """Move a saved settings file whose content cannot be read out of the way,
    keeping it: renamed to ``deployment.json.unreadable-<UTC stamp>`` beside
    it, so nothing is saved until Settings saves again. Refused for a file
    that can be read, and for one that cannot be opened (a read the system
    refused, said by its class's next step, BACKLOG 120; a directory), which
    is fixed where it is, never renamed."""
    place = _place(environ)
    if not isinstance(place, Path):
        return RepairOutcome(False, f"Nothing was replaced: {place}.")
    try:
        with _locked(place):
            current = deployment_settings.read_file(place)
            if current.problem is None:
                return RepairOutcome(False, "The saved settings file can be read; nothing was "
                                            "replaced.")
            if not current.repairable:
                return RepairOutcome(False, (
                    f"Nothing was replaced: {current.problem}. "
                    + (f"{current.next_step} It is never renamed." if current.next_step else
                       "A file that cannot be opened is fixed where it is (its permissions, or "
                       "the disk), never renamed.")))
            kept = _kept_name(place, datetime.now(timezone.utc))
            os.rename(place, kept)
    except FileLockBusy as exc:
        return RepairOutcome(False, f"Nothing was replaced: {exc}; try again.")
    except _LockNotOpenedError as exc:
        return RepairOutcome(False, f"Nothing was replaced: {exc}")
    except OSError as exc:
        return RepairOutcome(False, "Nothing was replaced: " + _refused(
            place, exc, system_refusals.RENAME, "cannot be renamed"))
    return RepairOutcome(True, (f"The unreadable settings file was renamed to {kept} and kept. "
                                "Nothing is saved now: choose the data locations again."), kept)
