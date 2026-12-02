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
     "items": {role: {"level", "reason", "sha256", "size_bytes"}},
     "refused": {field: "the words after its name"}}

``refused`` is written only by a build refused for its numbers (`refused`):
which fields the refusal is about, so the page that started the job names
each by its own label (T08, 2026-11-30); a reader of an older file finds no
such key. An item holds ``cause`` and ``counts`` only when it was given them
(`item`): a package job's test results are said as one item per data version,
with how many were added, here already, not added and not registered
(docs/working/packages/SPEC.md I.3.6, lane Q3, 2026-12-02).

`total` is null when it is not known: there are no made-up percentages and no
time estimate. A CLI run by hand passes no file (`path=None`): nothing is
written, and the parent is not watched.

**The parent is watched** (`check_parent`): the runner is the child's parent,
and a child whose parent is no longer the runner (the service died, and the
child was adopted) raises `JobOrphaned`, a `BaseException` like the SIGINT a
cancel sends (`KeyboardInterrupt`), so the child's cleanup paths that already
end a cancel end it too: it removes its own staging and exits **before it
publishes anything**. The check runs at every tick (`stage`, `advance`,
`item`), and the child calls it once more immediately before each publish.
**The runner names itself**: it starts the child with its own pid in
`OWNER_ENV`, and that pid is the parent the child must have. So a child
adopted before it built its `JobProgress` (the service died during the
child's imports, which take about a second for a build) is seen as orphaned
at its first check too, and never publishes the staging it makes after the
service's next start has removed what the job owned then
(`TrainingManager.open_records`). A child started otherwise with a progress
file (by hand) watches the parent it had when it built its `JobProgress`.

**A cancel that lands while the child starts waits for it**: the runner
starts the child with SIGINT blocked (`training_manager._started_with_sigint_held`,
as it starts a test run), so a cancel's SIGINT that arrives while the
interpreter still starts stays pending instead of ending the start with an
ordinary exit status (Python turns it into a KeyboardInterrupt there and exits
1, which reads as the job's own failure). `JobProgress` unblocks it when it is
built, and a pending one is taken there, as the KeyboardInterrupt of any
cancel. So a child builds its `JobProgress` first, before its staging and
before its long work: until then a cancel waits (up to the stop's SIGINT
grace, after which SIGTERM ends it).

**Publishing is the commit point.** After a successful publish the child
writes the stage `PUBLISHED` and exits 0; a record the service finds
interrupted after that stage is complete (`after_publish`). *Since the
package round (review P3-R1, 2026-12-01)* the stage `PUBLISHED` is written
without a parent check, and from it on the parent is no longer watched: the
check exists to stop a child before it publishes, and a child that has
published has committed, so the service's death then never keeps the stage
`PUBLISHED` or the items said after it from the file. (Checked first, an
orphan landing during the publish lost the stage, and the job read as
interrupted with its work published.)

A progress file that cannot be written is logged, never raised: the file is
for display and for that one fact, and a job must not fail because its
progress could not be shown.

Standard library only, with `src.config.atomic_json` and the settings' UTC
stamp (`src.config.deployment_settings.utc_stamp`); the reader also holds what
it read to the plain-data rule (`src.utils.checkpoint_paths`, imported when it
reads, so a child that only writes never loads it).

Module: src/utils/job_progress.py
"""
from __future__ import annotations

import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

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
#: The environment variable in which the runner names its own pid to the
#: child it starts: the parent that child must have (`check_parent`).
OWNER_ENV = "SHEPHERD_JOB_OWNER_PID"

__all__ = ["FORMAT", "JobOrphaned", "JobProgress", "OWNER_ENV", "PUBLISHED", "SUFFIX",
           "progress_file", "read_progress"]


class JobOrphaned(BaseException):
    """The child's parent (the service that started it) is gone: the child
    removes its staging and exits before it publishes anything. A
    `BaseException`, as a cancel's `KeyboardInterrupt` is, so the cleanup that
    ends a cancel ends this too."""


def _runner_pid() -> Optional[int]:
    """The pid the runner named in `OWNER_ENV`, or None (not started by the
    runner, or not a pid)."""
    raw = os.environ.get(OWNER_ENV, "")
    try:
        pid = int(raw)
    except ValueError:
        return None
    return pid if pid > 1 else None


def progress_file(directory: Path, job_id: str) -> Path:
    """Where job `job_id`'s progress is written in `directory`: beside its
    record, ``<job_id>.progress.json``."""
    return Path(directory) / f"{job_id}{SUFFIX}"


class JobProgress:
    """What a data job's child is doing, written to its progress file.

    Built first, before the child's staging and long work: with a progress
    file it takes the SIGINT the runner held while the child started (a
    pending cancel ends the child here, as a KeyboardInterrupt), and from then
    on the parent is watched.

    Args:
        path: the file the runner named (``--progress-file``); None for a CLI
            run by hand, which writes nothing and watches no parent.
        min_interval: the least time between two writes by `advance`; a stage,
            an item and the last step of a count are written at once.
    """

    def __init__(self, path: Optional[Path], *, min_interval: float = 0.5) -> None:
        self.path = Path(path) if path is not None else None
        self.min_interval = float(min_interval)
        #: The parent this child must have: the runner, by the pid it named
        #: (`OWNER_ENV`); else the parent it had when it began to report.
        self._parent = _runner_pid() or os.getppid()
        name = self.path.name if self.path is not None else ""
        self._state: Dict[str, Any] = {
            "format": FORMAT,
            # The runner names the file after the job (`progress_file`).
            "job_id": name[:-len(SUFFIX)] if name.endswith(SUFFIX) else None,
            "updated_at": None, "stage": None, "role": None, "done": 0, "total": None,
            "unit": None, "items": {},
        }
        self._written_at: Optional[float] = None
        if self.path is not None and hasattr(signal, "pthread_sigmask"):
            # The runner started this child with SIGINT blocked; a cancel
            # that came while it started is pending, and is taken here.
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})

    def check_parent(self) -> None:
        """Raise `JobOrphaned` when this child's parent is not the runner
        that started it (the service died, and the child was adopted; also
        before this `JobProgress` was built). Nothing is checked for a CLI run
        by hand (no progress file), nor once the stage `PUBLISHED` is written:
        the child has committed (module docstring)."""
        if self.path is None or self._state["stage"] == PUBLISHED:
            return
        now = os.getppid()
        if now != self._parent:
            raise JobOrphaned(f"the service that started this job (pid {self._parent}) is gone; "
                              "nothing more is published")

    def stage(self, name: str, *, role: Optional[str] = None, total: Optional[int] = None,
              unit: Optional[str] = None) -> None:
        """A new stage (``downloading``, ``checking``, ``building``,
        `PUBLISHED`, ...), its count started at 0 of `total` (None: not
        known). Written at once, after the parent check; `PUBLISHED`, said
        after a publish, with none (module docstring)."""
        if name != PUBLISHED:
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
             sha256: Optional[str] = None, size_bytes: Optional[int] = None,
             cause: Optional[str] = None, counts: Optional[Mapping[str, int]] = None) -> None:
        """How far one role's file got (its level), and why it stopped there
        (`reason`), with its digest and size once known, and, given one, what
        is in the way as a code a page chooses its way forward by (`cause`,
        `source_store.SourceRefused.cause`; review fix R12S-4, 2026-12-01: the
        item holds the key only then, so an item without one reads as
        before), and, given them, how many of each state it stands for
        (`counts`, a package job's test results, held the same way). Written
        at once, after the parent check."""
        self.check_parent()
        self._state["items"][role] = {"level": level, "reason": reason, "sha256": sha256,
                                      "size_bytes": size_bytes}
        if cause is not None:
            self._state["items"][role]["cause"] = cause
        if counts is not None:
            self._state["items"][role]["counts"] = {str(key): int(value)
                                                    for key, value in counts.items()}
        self._write()

    def refused(self, fields: Mapping[str, str]) -> None:
        """Which number fields the child's refusal is about, each with the
        words after its name (`src.kg.workspace_build.BuildRefused.fields`),
        so the page that started the job names each by its label. Written at
        once, after the parent check."""
        self.check_parent()
        self._state["refused"] = {str(key): str(words) for key, words in fields.items()}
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
    (unreadable, not JSON, another format, a job id that is not a string, or
    not plain data): such a file says nothing about the job. Read for display
    and for the `PUBLISHED` stage only; it is never a provenance input.

    **What it holds is plain data** (`checkpoint_paths.plain_data`, the one
    rule for a value read from a file that an answer carries; review fix
    DS-R1, 2026-12-01): the job's status carries it whole, and JSON's escapes
    let a file hold a lone surrogate (``"\\ud800"``), which no answer can
    encode. One in an item's reason made the Sources view's whole answer
    fail. The child never writes one (`write_json_atomic` refuses it), so
    such a file was not written by a job, and is read as none."""
    from src.utils.checkpoint_paths import plain_data_problem

    try:
        document = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    # The rule first and alone (review fix R12S-R3-N2, 2026-12-01), as every
    # reader of a file an answer carries applies it.
    if plain_data_problem(document) is not None:
        return None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        return None
    if not isinstance(document.get("items", {}), dict) or not isinstance(
            document.get("job_id"), (str, type(None))):
        return None
    return document
