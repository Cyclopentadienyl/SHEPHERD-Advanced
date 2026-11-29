"""
A data job's progress, as its child reports it and the job runner reads it
==========================================================================
The Datasets round's data jobs (a source download batch, a workspace build;
INTERFACE_SPEC §2.7) run as children of the job runner
(`src.api.services.training_manager`), which appends ``--job-id <id>
--progress-file <path>`` to their command line. The child reports what it is
doing through `JobProgress`, and the runner reads it back with
`read_progress` for the job's status (`TrainingManager.job_status`).

**The file** is one JSON document, written whole each time (`write_json_atomic`,
0600), never appended::

    {"format": "shepherd-job-progress/1", "job_id": "...", "updated_at": "...Z",
     "stage": "...", "role": null, "done": 0, "total": null, "unit": null,
     "items": {role: {"level", "reason", "sha256", "size_bytes"}}}

`total` is null when it is not known: there are no made-up percentages and no
time estimate. A CLI run by hand passes no file (`path=None`): nothing is
written, and the parent is not watched.

**The parent is watched** (`check_parent`): the runner is the child's parent,
and a child whose parent changed (the service died, and the child was
adopted) raises `JobOrphaned`, a `BaseException` like the SIGINT a cancel
sends (`KeyboardInterrupt`), so the child's cleanup paths that already end a
cancel end it too: it removes its own staging and exits **before it publishes
anything**. The check runs at every tick (`stage`, `advance`, `item`), and the
child calls it once more immediately before each publish. What it cannot see:
a parent that died before the child built its `JobProgress` (the first second
of the child's start), since the parent is the one the child had then; the
service's next start marks such a job interrupted and removes its staging
(`TrainingManager.open_records`), so the child's own publish then finds
nothing to publish.

**Publishing is the commit point.** After a successful publish the child
writes the stage `PUBLISHED` and exits 0; a record the service finds
interrupted after that stage is complete (`after_publish`).

A progress file that cannot be written is logged, never raised: the file is
for display and for that one fact, and a job must not fail because its
progress could not be shown.

Standard library only, with `src.config.atomic_json` and the settings' UTC
stamp (`src.config.deployment_settings.utc_stamp`).

Module: src/utils/job_progress.py
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.config.atomic_json import write_json_atomic
from src.config.deployment_settings import utc_stamp

logger = logging.getLogger(__name__)

#: The progress file's format, compared exactly by `read_progress`.
FORMAT = "shepherd-job-progress/1"
#: The stage a child writes once its publish has succeeded (the commit point).
PUBLISHED = "published"
#: The progress file's name beside a job's record: ``<job_id>.progress.json``.
SUFFIX = ".progress.json"
#: The file's mode: the job record's (0600), beside which it sits.
FILE_MODE = 0o600

__all__ = ["FORMAT", "JobOrphaned", "JobProgress", "PUBLISHED", "SUFFIX", "progress_file",
           "read_progress"]


class JobOrphaned(BaseException):
    """The child's parent (the service that started it) is gone: the child
    removes its staging and exits before it publishes anything. A
    `BaseException`, as a cancel's `KeyboardInterrupt` is, so the cleanup that
    ends a cancel ends this too."""


def progress_file(directory: Path, job_id: str) -> Path:
    """Where job `job_id`'s progress is written in `directory`: beside its
    record, ``<job_id>.progress.json``."""
    return Path(directory) / f"{job_id}{SUFFIX}"


class JobProgress:
    """What a data job's child is doing, written to its progress file.

    Args:
        path: the file the runner named (``--progress-file``); None for a CLI
            run by hand, which writes nothing and watches no parent.
        min_interval: the least time between two writes by `advance`; a stage,
            an item and the last step of a count are written at once.
    """

    def __init__(self, path: Optional[Path], *, min_interval: float = 0.5) -> None:
        self.path = Path(path) if path is not None else None
        self.min_interval = float(min_interval)
        #: The parent this child had when it began to report: the runner.
        self._parent = os.getppid()
        name = self.path.name if self.path is not None else ""
        self._state: Dict[str, Any] = {
            "format": FORMAT,
            # The runner names the file after the job (`progress_file`).
            "job_id": name[:-len(SUFFIX)] if name.endswith(SUFFIX) else None,
            "updated_at": None, "stage": None, "role": None, "done": 0, "total": None,
            "unit": None, "items": {},
        }
        self._written_at: Optional[float] = None

    def check_parent(self) -> None:
        """Raise `JobOrphaned` when the parent this child began with is no
        longer its parent (the service died, and the child was adopted).
        Nothing is checked for a CLI run by hand (no progress file)."""
        if self.path is None:
            return
        now = os.getppid()
        if now != self._parent:
            raise JobOrphaned(f"the service that started this job (pid {self._parent}) is gone; "
                              "nothing more is published")

    def stage(self, name: str, *, role: Optional[str] = None, total: Optional[int] = None,
              unit: Optional[str] = None) -> None:
        """A new stage (``downloading``, ``checking``, ``building``,
        `PUBLISHED`, ...), its count started at 0 of `total` (None: not
        known). Written at once, after the parent check."""
        self.check_parent()
        self._state.update(stage=name, role=role, done=0, total=total, unit=unit)
        self._write()

    def advance(self, done: int, total: Optional[int] = None) -> None:
        """`done` of the stage's count (and its `total` once known). The
        parent is checked every time; the file is written at most every
        `min_interval` seconds, and at once when `done` reaches the total."""
        self.check_parent()
        self._state["done"] = int(done)
        if total is not None:
            self._state["total"] = int(total)
        finished = self._state["total"] is not None and self._state["done"] >= self._state["total"]
        if (finished or self._written_at is None
                or time.monotonic() - self._written_at >= self.min_interval):
            self._write()

    def item(self, role: str, level: str, *, reason: Optional[str] = None,
             sha256: Optional[str] = None, size_bytes: Optional[int] = None) -> None:
        """How far one role's file got (its level), and why it stopped there
        (`reason`), with its digest and size once known. Written at once,
        after the parent check."""
        self.check_parent()
        self._state["items"][role] = {"level": level, "reason": reason, "sha256": sha256,
                                      "size_bytes": size_bytes}
        self._write()

    def _write(self) -> None:
        if self.path is None:
            return
        self._state["updated_at"] = utc_stamp()
        try:
            write_json_atomic(self.path, self._state, file_mode=FILE_MODE)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("The job's progress could not be written to %s: %s", self.path, exc)
        self._written_at = time.monotonic()


def read_progress(path: Path) -> Optional[Dict[str, Any]]:
    """The progress file at `path`, or None when it is absent or is not one
    (unreadable, not JSON, another format, a job id that is not a string):
    such a file says nothing about the job. Read for display and for the
    `PUBLISHED` stage only; it is never a provenance input."""
    try:
        document = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        return None
    if not isinstance(document.get("items", {}), dict) or not isinstance(
            document.get("job_id"), (str, type(None))):
        return None
    return document
