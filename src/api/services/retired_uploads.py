"""
What the retired browser receiver left: removed at the service's start
======================================================================
The owner's rule of 2026-12-01 retired the browser upload path ("This
computer" in Datasets, ``POST /api/v1/uploads/{kind}``): the client sees only
the web interface, and every dataset and model exists only on the server. That
receiver staged each sent file beside the folder it was sent into, in
``<folder>/.incoming/``: ``up-<id>`` (and ``up-<id>.part`` while it streamed)
for a source role's file in the source files folder, a directory ``up-<id>/``
holding the user's file for a case file in the results registry. Its own sweep
removed one a day after it was last written, but it ran only when another file
was sent into that folder, which no longer happens; a case file left there can
be patient-level data (BACKLOG 79 (e)).

**At the service's start** (`sweep`, called from `src.api.main`'s lifespan) the
source files folder and the results registry in effect each lose the
receiver's own entries of their ``.incoming/`` that are older than a day, as
its own sweep removed them, and so do the two in effect before the start
applied a pending change of either (`folders`, read by the lifespan before that
apply: the receiver staged its files where the folder was when they were sent,
and a change saved but not applied is applied at the next start, the
upgrade's own among them; *2026-12-02, the lane's review SRV-1: the sweep read
the folders after that apply only, so a pending change left the old folder's
entries unswept for good*). Nothing else is removed: a job's staging
(``.incoming/<job_id>/``, the job runner's, `TrainingManager.open_records`), a
younger entry, any other name, and an ``.incoming`` that is not a directory of
its own (a link is never followed) are left as they are. An entry is removed
whole without following a link (a link is removed, never its target). One that
cannot be removed is left and logged; the start never fails on it.

Module: src/api/services/retired_uploads.py
"""
from __future__ import annotations

import logging
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Iterable, List, Mapping, Optional

from src.config import server_settings

logger = logging.getLogger(__name__)

__all__ = ["INCOMING", "LEFT_AFTER_SECONDS", "folders", "sweep", "sweep_folder"]

#: Where the receiver staged a folder's sent files, beside its own contents.
INCOMING = ".incoming"
#: How old a left entry is before it is removed: a day, as the receiver's own sweep.
LEFT_AFTER_SECONDS = 86400.0
#: The receiver's own entries, and only those: a file or a directory named by an
#: upload id, or a file still being received (``.part``).
_ENTRY = re.compile(r"up-[0-9a-f]{32}(\.part)?")


def _remove(entry: Path) -> bool:
    """Remove one entry: a directory with what it holds, else the name itself (a
    link is removed, never followed); whether it is gone."""
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        if stat.S_ISDIR(mode):
            shutil.rmtree(entry)
        else:
            entry.unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        logger.warning("A file the retired browser receiver left could not be removed (%s): %s",
                       entry, exc)
        return False
    return True


def sweep_folder(root: Path, *, older_than_seconds: float = LEFT_AFTER_SECONDS,
                 now: Optional[float] = None) -> List[str]:
    """**The receiver's own entries of ``<root>/.incoming`` older than
    `older_than_seconds`, removed** (module docstring), by the time each was last
    written; the names removed. Nothing else there is touched."""
    incoming = Path(root) / INCOMING
    try:
        if not stat.S_ISDIR(incoming.lstat().st_mode):
            return []
        entries = list(incoming.iterdir())
    except OSError:
        return []
    cutoff = (time.time() if now is None else now) - older_than_seconds
    removed: List[str] = []
    for entry in sorted(entries):
        if not _ENTRY.fullmatch(entry.name):
            continue
        try:
            written = entry.lstat().st_mtime
        except OSError:
            continue
        if written < cutoff and _remove(entry):
            removed.append(entry.name)
    return removed


def _folders(environ: Optional[Mapping[str, str]]) -> Iterable[Path]:
    for setting in (server_settings.sources_directory(environ),
                    server_settings.cohort_registry(environ)):
        if setting.available:
            yield Path(setting.value)


def folders(environ: Optional[Mapping[str, str]] = None) -> List[Path]:
    """The source files folder and the results registry in effect, each that is
    set: where the receiver staged what it was sent. None when they cannot be
    read (logged): never raises."""
    try:
        return list(_folders(environ))
    except Exception as exc:  # noqa: BLE001 - a start never fails on this
        logger.warning("The folders the retired browser receiver used could not be read: %s", exc)
        return []


def sweep(environ: Optional[Mapping[str, str]] = None, *, also: Iterable[Path] = ()) -> int:
    """**At the service's start**: the receiver's left entries of the source
    files folder and of the results registry in effect, and of `also` (the two
    in effect before the start applied a pending change, `folders` read then),
    removed (`sweep_folder`), each folder once; how many. Never raises: whatever
    fails is logged and left."""
    removed = 0
    swept: List[Path] = []
    for folder in [*also, *folders(environ)]:
        if folder in swept:
            continue
        swept.append(folder)
        try:
            gone = sweep_folder(folder)
        except Exception as exc:  # noqa: BLE001 - a start never fails on this
            logger.warning("%s could not be swept of the retired browser receiver's files: %s",
                           folder / INCOMING, exc)
            continue
        if gone:
            logger.info("Removed %d file(s) the retired browser receiver left in %s",
                        len(gone), folder / INCOMING)
        removed += len(gone)
    return removed
