"""
SHEPHERD-Advanced Training Manager Service — the job runner
===========================================================
Runs the service's jobs as subprocesses, one per slot, and reads what they
leave; also reads training metrics and reports system resources.

Module: src/api/services/training_manager.py
Absolute Path: /home/user/SHEPHERD-Advanced/src/api/services/training_manager.py

Purpose:
    Provide an API-layer service that:
    - Runs each job type's own script as a subprocess (M5): **training**,
      scripts/train_model.py with its config in a temp YAML, and **test runs**,
      scripts/measure_scorer.py on one registered cohort version, measuring a
      model by the evaluation protocol asked (`--mode <protocol>`), once
      `src.evaluation.protocols` has judged that the listed model's
      capabilities and the listed version admit it; and the Datasets round's
      **data jobs** (a source download batch, a workspace build, a package
      export or import: `start_data_job`), each with the script its own
      `JOB_TYPES` row names
    - Holds **two slots, one per resource** (`JobType.resource`): the **GPU
      slot** (training and test runs) and the **data slot** (data jobs). A job
      that is running or stopping keeps its slot, whatever its type, and only
      a GPU start reads the deployment's GPU lock (src/utils/gpu_lock.py), so
      a GPU job a CLI started elsewhere is refused early, naming its holder. A
      data job never reads or takes that lock, needs no CUDA and no
      workspaces root of the runner's, and never blocks serving
    - Tracks each job's own process, status, exit code and output tail; the
      latest job of each type keeps its state after it ends. A data job also
      has a **record** on disk (`open_records`, `job_records_directory`), the
      little a restart needs: a job left running by a service that died reads
      ``interrupted`` at the next start, and the paths it owned are removed
    - Stops a job by type, or by its exact id (`cancel_job`; `stop_training`
      and `cancel_test` take the id they were shown): SIGINT
      (CTRL_BREAK_EVENT on Windows) to its main process, then SIGTERM, then
      SIGKILL to its whole process group; a training stop never reaches a
      test run, nor the reverse, and a stop bound to an id never reaches a
      job started since
    - **Each job leads its own process group** (review of 8242b47, P2-3), so
      any process it forks without exec, which shares the GPU lock's open
      file, ends with it: after its main process ends the monitor ends what is left
      of the group, and only then records how the job ended and frees the
      slot. A backend being stopped closes both slots, so nothing starts from
      then on, and stops the jobs they hold, in parallel (`close`,
      `end_running_jobs`, called by `src.api.main` once per shutdown: at the
      shutdown signal, or at the lifespan's end when no signal began the
      shutdown)
    - Reads training metrics from MetricsLogger's JSON log files, and, once a
      test run has ended, what it published (its `--outcome` file) and whether
      that report is kept and registered (the registration's one helper)
    - Lists checkpoint files with metadata
    - Reports GPU/RAM resource stats via nvidia-smi subprocess

Architecture Note:
    This module lives in src.api.services, NOT in src.training.
    The webui layer imports this service (webui -> api is allowed).
    Training and measurement are invoked via subprocess to respect
    import-linter rules and avoid blocking the API event loop. The runner is
    `training_manager` reshaped in place (PLAN_TEST_RESULTS §4.0, §6): its
    training entry points (`start_training`, `stop_training`, `get_status`)
    keep their names and shapes, so the routes and the Training Console call
    it as before.

    **Each job's child takes the GPU lock itself** (the CLIs do, at the start
    of their `main`), so the lock follows the real worker and is released by
    the kernel however that process ends; the runner only checks it before
    starting, to refuse early.

    **A job's processes, on POSIX** (P2-3): the child calls `setpgid(0, 0)`
    before it runs the script (`process_group=0`), so it and every process
    it forks form a group of their own, never the backend's. A stop sends
    SIGINT to the main process only, the graceful path (training stops where
    it stands, measure_scorer says cancelled), and SIGTERM and SIGKILL to the whole
    group, as systemd's ``KillMode=mixed`` does. Once the main process has
    been waited for, the monitor ends whatever of the group is left
    (SIGTERM, then SIGKILL), reaping any of its zombies this process adopted;
    on Linux a member counts as left only while it is not a zombie
    (`/proc/<pid>/stat`), since a zombie holds no descriptor, so not the lock.
    A group is recorded only for a process this module started, with a pid
    above 1, that leads it; anything else is signalled through its own
    methods, so a group signal can never reach every process (pid 1) or the
    backend's own group.

    **On Windows** (the backend is untested there): the job gets its own
    console process group (CREATE_NEW_PROCESS_GROUP), which CTRL_BREAK_EVENT
    is sent to; a backend with no console cannot send it (`OSError`), and the
    stop goes on to TerminateProcess, which ends the main process only.
    A child process there is spawned, not forked, and does not inherit the
    lock's handle; the release of a dead process's file lock by the system
    can be delayed. A Job Object, the true equivalent of a process group, is
    not added while the Windows backend is untested.

    **Nothing here gates access.** Every caller that starts, stops or lists
    applies D8 first, on its own request (`src/utils/operator_access.py`):
    the training routes through their FastAPI dependency, the Training
    Console's handlers through the Gradio helper. The Test tab's start and
    cancel (M5-2) do the same before calling `start_test` and `cancel_test`.

Dependencies:
    - subprocess: Launch job processes
    - signal: Send stop signals
    - json: Read metrics logs
    - yaml: Write config files
    - pathlib: File path handling
    - psutil (optional): RAM monitoring

Called by:
    - src/api/routes/training.py (the training and test-run endpoints) and
      src/api/routes/system.py (system resources)
    - src/api/main.py (the serving lifecycle's `serving_refusal`; at startup
      `open` and `open_records`, at shutdown `close` and `end_running_jobs`)
    - src/api/services/backend_control.py (Restart Backend and Stop service:
      refused while any slot holds a job, `close_if_idle`)
    - src/api/services/data_locations.py (an Apply of the data locations,
      gated key by key: `run_with_slots`, `busy_reason`)
    - the data jobs' services: src/api/services/source_acquisition.py and
      workspace_builds.py (`new_job_id`, `start_data_job`, `job_status`)
    - the WebUI in process: src/webui/components/training_console.py,
      finetune_page.py and test_page.py (starts, stops, statuses), chips.py
      (the GPU chip, `active_job`) and diagnosis_panel.py (system resources);
      Datasets' sources_view.py and build_form.py (`last_job`, `cancel_job`,
      `running_jobs`, `busy_reason`)
    - scripts/probe_deployment.py (its own runner, without records)
    - the package jobs' service (`docs/working/packages/SPEC.md` B, C; the
      package round, 2026-12-01: lane P4's src/api/services/packages.py)
      starts ``package_export`` and ``package_import`` through `new_job_id`
      and `start_data_job`, refuses a run that a training writes now
      (`writing_run_dirs`), and before an export sweeps the staging that
      earlier exports left on a drive pulled while they ran
      (`remove_leftovers`)

Version: 2.0.0
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any, Callable, Deque, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set,
    Tuple, TypeVar,
)

import yaml

from src.api.services.response_models import UNEXPECTED_IN_LOG
from src.config import deployment_settings, server_settings, system_refusals
from src.config.deployment_settings import KEY_REGISTRY, KEY_TRANSFER_DIR
from src.config.atomic_json import ensure_directory, write_json_atomic
from src.config.serving_device import requested_serving_device
from src.utils.gpu_lock import (
    OPEN_FILES,
    OTHER_CAUSE,
    STOP_INFERENCE,
    TOO_MANY_OPEN_FILES,
    held_by_inference,
    lock_state,
)
from src.utils.job_progress import (
    OPEN_STATUSES,
    OWNER_ENV,
    PUBLISHED,
    RECORD_FORMAT,
    job_records_directory,
    progress_file,
    read_progress,
)
from src.utils.job_progress import job_id_kind as _job_id_kind
from src.utils.job_progress import read_record as _read_record
from src.utils.job_progress import record_path as _record_path
from src.utils.logger import SAID_MARK, TRACEBACK_MARK
from src.utils.training_device import DEVELOPMENT_DEVICE_REF, NO_USABLE_GPU

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Project root (two levels up from src/api/services/)
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

#: The runner's two resources, one slot each (`JobType.resource`): the GPU
#: (training and test runs) and the data slot (the Datasets round's source
#: downloads and workspace builds). One job runs per slot.
GPU, DATA = "gpu", "data"
RESOURCES: Tuple[str, ...] = (GPU, DATA)
#: How a sentence names each slot.
_SLOT_WORDS = {GPU: "the GPU slot", DATA: "the data slot"}

#: The statuses that hold a slot, for every job type: a job being stopped
#: still runs until its process has ended.
BUSY_STATUSES = ("running", "stopping")

# A data job's record format (`RECORD_FORMAT`, `open_records`) and the statuses
# a service that died can leave (`OPEN_STATUSES`: ``starting`` and the busy
# ones) are `src.utils.job_progress`'s, with the record's one reader
# (`_read_record`) and its directory (`job_records_directory`): a data job's
# child reads its record too (`job_progress.started_by_runner`), and `src.utils`
# may not import this module.
#: The newest records kept per job type (§4.2): enough for a restart, never a history.
RECORDS_KEPT = 50
#: A record's mode, and its directory's: they name server paths.
RECORD_FILE_MODE = 0o600
#: The key of a data job's `inputs` that holds the workspaces root it was
#: started against: an owned path directly inside that root is removed
#: against it, never against the setting as it reads later (§2.7).
INPUTS_WORKSPACES_ROOT = "workspaces_root"
#: The staging directory a data job may own paths in, whatever its root.
INCOMING = ".incoming"
#: **A start resolved from a reading of the saved settings that an Apply has
#: replaced since** (`start_from_one_reading`): refused under the lock, before
#: its slot, as every refusal is, and resolved again from a new reading, at
#: most `READING_ATTEMPTS` times (the review of `88bbccd`, DS-R2, 2026-12-01).
#: The next step comes before "Nothing was started.", as in the runner's other
#: refusals, so a page says it once (`training_console.not_started`); no
#: semicolon (the WebUI skill's message shape; 2026-12-01, JS-5).
SETTINGS_APPLIED_MEANWHILE = ("Settings were applied while this job was being prepared, so "
                              "what it read is no longer in use. Start it again. "
                              "Nothing was started.")
READING_ATTEMPTS = 3
#: What a data job's status says when its service stopped while it ran.
INTERRUPTED = "Interrupted when the service stopped."
INTERRUPTED_AFTER_PUBLISH = ("Interrupted when the service stopped, after its result was "
                             "published; it is complete.")

#: Lines of a job's own output (stdout and stderr, merged) kept in memory, per
#: job; the latest job of each type keeps its tail after it ends.
LOG_TAIL_LINES = 1000
_MAX_LINE_CHARS = 4000


# ---------------------------------------------------------------------------
# What a job's output tail keeps (PLAN §6, R-INT1-2; decided by the planner
# under LR-S 三, 2026-12-08)
# ---------------------------------------------------------------------------
#: The first line of a Python traceback as the interpreter and ``logging``
#: print it; the block it starts runs to its exception line.
TRACEBACK_HEAD = "Traceback (most recent call last):"
#: A traceback's first line: `TRACEBACK_HEAD`, or the one of an exception
#: group (Python 3.11 and later), drawn indented and with its tree's ``+``.
_HEAD = re.compile(r"(?:Traceback|\s*\+ Exception Group Traceback) \(most recent call last\):")
#: An exception group's own exception line, in its tree (``  | ExceptionGroup:
#: two (2 sub-exceptions)``); its frames are indented further after the bar.
_GROUP_RAISED = re.compile(r"\s*\| ([A-Za-z_][\w.]*)(?::|\s*$)")
#: The lines Python prints between the tracebacks of a chain of exceptions.
_CHAINED = ("During handling of the above exception, another exception occurred:",
            "The above exception was the direct cause of the following exception:")
#: An exception line's type, before its message (``RuntimeError: …``,
#: ``_pickle.UnpicklingError: …``, a bare ``KeyboardInterrupt``).
_RAISED = re.compile(r"([A-Za-z_][\w.]*)(?::|\s*$)")


#: The words that lead `unexpected_output_line`'s line, up to the job's id.
_UNEXPECTED_LEAD = (f"{UNEXPECTED_IN_LOG[:1].upper()}{UNEXPECTED_IN_LOG[1:]} with this job's "
                    "whole output (job ")


def unexpected_output_line(job_id: str, raised: str | None) -> str:
    """The one line a traceback in a job's output becomes in its tail: the
    shared words for an unexpected error (`UNEXPECTED_IN_LOG`), where the
    whole output is (the service log, under the job's id: never a path) and
    the exception's type as the reference, never its message."""
    return f"{_UNEXPECTED_LEAD}{job_id})" + (f"; Ref: {raised}" if raised else "")


def is_unexpected_output_line(line: str) -> bool:
    """Whether a line of a job's tail is the one line a traceback became
    (`unexpected_output_line`), so a reader of the tail tells it from the
    job's own words printed after it (`build_form.build_reason`)."""
    return line.strip().startswith(_UNEXPECTED_LEAD)


class OutputTail:
    """**The one rule for what a job's output tail keeps**, applied where the
    output is read (`TrainingManager._drain`), so every reader of the tail
    takes it: the job's error message (`_failure_text`), the API's views of
    the job and the pages' "Last output" (Training, Fine-tune, Test, and the
    data jobs' notices), all through `_Job.tail`.

    The job's own lines are kept as they come, so a running job's progress
    reads at once, and so are its refusals and results (``<script>: refused:
    <plain words>``, "Not exported: …", "Report: …"), which keep their
    specific guidance. A Python traceback is not this program's words: it can
    carry a loader's text, a device, an address, markup or a path (LR-S 三:
    "非預期例外不得直接將原始錯誤文字透過 toast、頁尾或 Details 顯示給所有人"),
    so it becomes one line (`unexpected_output_line`) naming the last
    exception's type. Two kinds, each with its own end:

    - **one a job script logged** (``exc_info``) and went on after: every line
      of it after `TRACEBACK_MARK` (the scripts' `logger.job_logging`), so it
      ends at the first line without the mark, the script's own words again
      (the review of lane G, LR2G-TAIL-1: "Not exported: …" after
      `package_transfer`'s warning about a checkpoint torch cannot read was
      dropped as the exception's message);
    - **one the interpreter printed** (a program dying, a worker process):
      from `_HEAD` (an exception group's too) to its exception line and
      whatever follows that line (a chain of tracebacks, a message on more
      lines) until the program's own next line (`_OWN_LINE`: a record in a
      job script's own logging format, or its name first).

    **A traceback logged with a refusal the job says itself, by its class**
    (every line after `SAID_MARK`, `logger.SAID`; K01 part 2, fix round 2,
    P1-1, BACKLOG 123, 2026-12-21) is not kept and gets no line: the job's own
    words say the refusal by N3's class and step, so the tail never calls it
    "An unexpected error" (a build whose read of an input the system refused
    had its job record and the build form say that line, "Ref:
    PermissionError").

    The whole output, the traceback's text included, is the service log's
    (`TrainingManager._drain`). A traceback is held until it ends, so the
    tail never shows part of one; one the output ends inside is said the
    same way (`close`)."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.block = False
        self.logged = False
        self.group = False
        self.raised: str | None = None
        self.after = False

    def _said(self) -> list[str]:
        line = unexpected_output_line(self.job_id, self.raised)
        self.block, self.logged, self.group, self.raised, self.after = False, False, False, None, False
        return [line]

    def _read(self, text: str) -> None:
        """One line of a traceback: what it says of the exception's type (the
        last exception's, in a chain)."""
        head = _HEAD.match(text)
        if head or text.strip() in _CHAINED or not text.strip():
            if head:
                self.after, self.group = False, self.group or not text.startswith(TRACEBACK_HEAD)
            return
        if self.after:
            return                              # the message's next lines, a note
        if self.group:
            found = _GROUP_RAISED.match(text)
            if found:                           # the group's own exception line
                self.raised, self.after = found.group(1).rsplit(".", 1)[-1], True
            return
        if text[:1].isspace():
            return                              # a frame, its code, its marks
        found = _RAISED.match(text)
        self.raised = found.group(1).rsplit(".", 1)[-1] if found else None
        self.after = True

    def feed(self, line: str) -> list[str]:
        """The tail's lines for one line of output (none while a traceback is
        read; its one line once the program's own next line comes)."""
        if line.startswith(SAID_MARK):
            # The service log's alone; a traceback read before it ends here.
            return self._said() if self.block else []
        if line.startswith(TRACEBACK_MARK):
            said = self._said() if self.block and not self.logged else []
            self.block = self.logged = True
            self._read(line[len(TRACEBACK_MARK):])
            return said
        if self.logged:
            return self._said() + self.feed(line)
        if not self.block:
            if _HEAD.match(line):
                self.block = True
                self._read(line)
                return []
            return [line]
        if self.after and _OWN_LINE.match(line):
            return self._said() + self.feed(line)
        self._read(line)
        return []

    def close(self) -> list[str]:
        """The tail's last line, when the output ended inside a traceback."""
        return self._said() if self.block else []

#: A stop's escalation: after SIGINT (CTRL_BREAK_EVENT on Windows), after
#: SIGTERM, after SIGKILL.
STOP_GRACE_SECONDS = 30.0
TERMINATE_GRACE_SECONDS = 10.0
KILL_GRACE_SECONDS = 10.0
#: How long the monitor waits for a job's output after its process has ended: a
#: process the job forked may keep the pipe open.
OUTPUT_GRACE_SECONDS = 5.0
#: How long a stop waits, once the process has ended, for its monitor to record
#: how (and to read what a test run left) before answering.
RESULT_WAIT_SECONDS = 60.0
#: The longest `end_running_jobs` takes for one job, so the longest a
#: stopping backend spends on its jobs, which it stops once per shutdown
#: (`src.api.main`'s `end_jobs`; P3-4): a stop's whole escalation, then the
#: wait for its monitor (or, for a job an operator is already stopping, the
#: same bound). **The two slots' jobs are stopped in parallel**, so two jobs
#: take no longer than one. The systemd unit's TimeoutStopSec covers it
#: (scripts/service/systemd/shepherd.service; root-cause review, P23-3), so
#: the service manager's SIGKILL never pre-empts this stop.
END_ACTIVE_JOB_SECONDS = (STOP_GRACE_SECONDS + TERMINATE_GRACE_SECONDS + KILL_GRACE_SECONDS
                          + RESULT_WAIT_SECONDS)

_SHA256 = re.compile(r"[0-9a-f]{64}")

#: The class every job's process is started with, as this module imported it.
#: Only a process started through it leads a group of its own (P2-3); a
#: stand-in that is not one (a test's) has no group and is signalled through
#: its own methods.
_POPEN = subprocess.Popen
#: **The signals that no longer reach a job because it leads its own process
#: group** (`_spawn_locked`; root-cause review, P23-2), by name, defined once
#: here where the decoupling is made: a terminal's Ctrl-C (SIGINT), Ctrl-\
#: (SIGQUIT) and hangup (SIGHUP), a SIGTERM sent to the hosting process
#: alone, and on Windows Ctrl-Break (SIGBREAK). Each process that hosts the
#: runner routes every one it does not handle otherwise to its own orderly
#: shutdown, which stops the job: the backend (`src.api.main`'s
#: `_ShutdownSignals`) and the deployment probe
#: (`_stop_on_termination_signals`). A name the platform lacks is skipped.
JOB_DETACHED_SIGNALS: Tuple[str, ...] = ("SIGINT", "SIGQUIT", "SIGHUP", "SIGTERM", "SIGBREAK")
#: How long the monitor lets a job's group settle after its main process was
#: waited for (processes a SIGTERM to the group has just reached, or that are
#: ending with it) before it says that processes remain and ends them.
_GROUP_SETTLE_SECONDS = 1.0
_GROUP_POLL_SECONDS = 0.05


# =============================================================================
# Job types
# =============================================================================
@dataclass(frozen=True)
class JobType:
    """What differs between the runner's job types.

    Statuses, for every type: idle (none started yet), running, stopping,
    then completed (exit 0), failed, or `stopped_status` after an operator's
    stop (for a test run and a data job, only when the stop is what ended
    it: `_final_status`). A data job's record starts as ``starting`` and may
    end as ``interrupted`` (`open_records`). A stop that arrives after the
    process ended on its own is refused and changes nothing.
    """

    name: str
    #: How a message names a job of this type, as a sentence's subject.
    noun: str
    #: The refusal of a stop when no job of this type is running.
    none_running: str
    #: Its script, relative to the project root: each job type names its own.
    script: str
    #: The status an operator's stop ends in: training's "stopped" (contract
    #: M3a; the run can be continued from its last snapshot) and a test run's
    #: "cancelled", distinct from failed and completed.
    stopped_status: str
    #: The slot a job of this type holds (`GPU` or `DATA`). Only a GPU start
    #: reads the GPU lock; a data job runs beside a GPU job, one at a time in
    #: its own slot, with a record (`open_records`) and a progress file
    #: (`src.utils.job_progress`).
    resource: str = GPU


#: The job types, by name. The data rows ("sources", "build", and the package
#: round's "package_export" and "package_import") are added by the lanes that
#: add their scripts, so no row names a script that does not exist
#: (INTERFACE_SPEC §2.7, §5.8; docs/working/packages/SPEC.md F.3).
JOB_TYPES: Dict[str, JobType] = {
    "training": JobType("training", "Training", "No training is running",
                        "scripts/train_model.py", "stopped"),
    "test": JobType("test", "A test run", "No test run is running",
                    "scripts/measure_scorer.py", "cancelled"),
    # A Get on Datasets › Sources (`src.api.services.source_acquisition`).
    "sources": JobType("sources", "A source download", "No source download is running",
                       "scripts/acquire_sources.py", "cancelled", resource=DATA),
    # A workspace build (L-build, 2026-11-29): Datasets › Workspaces' Build
    # workspace, through `src.api.services.workspace_builds.start_build`.
    "build": JobType("build", "A workspace build", "No workspace build is running",
                     "scripts/build_knowledge_graph.py", "cancelled", resource=DATA),
    # A package written to the transfer folder (Datasets › Workspaces' Export…, Models'
    # Export with its workspace…), through `src.api.services.packages.start_export`.
    "package_export": JobType("package_export", "A package export", "No package export is running",
                              "scripts/export_package.py", "cancelled", resource=DATA),
    # A package read from the transfer folder (Datasets › Workspaces' Import package…).
    "package_import": JobType("package_import", "A package import", "No package import is running",
                              "scripts/import_package.py", "cancelled", resource=DATA),
}


def start_failure_words(kind: JobType, exc: BaseException | None = None, *,
                        open_files: bool = False, lock_check: bool = False) -> str:
    """**Why a job of `kind` did not start when its process could not be
    started** (`_spawn_locked`: `Popen` raised; for a Fine-tune child also the
    system's refusal before it, of its run directory or its configuration file,
    `_launch_child_locked`, fix round 1, F1, and fix round 2, N2: its writing
    too; for every GPU start, the system's refusal of the GPU lock's check,
    `_slot_refusal_locked`, fix round 2, N1, `open_files` saying its class), the
    one message its start's answer, the job, its record and every page say
    (Codex's review of `768e217f`, S7-R2): the cause's class in our words, the
    next step and where the details are, never the exception's text, which can
    name a path, a limit or an argument (the WebUI skill's §9b); the caller
    writes that to the service log. Too many open files has its own words
    (`gpu_lock.TOO_MANY_OPEN_FILES`); any other cause, `exc` None included,
    is said as the process not started, the log having the cause; at the GPU
    lock's check (`lock_check`), where no process was tried, as the lock not
    checked (the probe of `db264a3a`, O2). The job is named by its type's noun
    ("training", "the test run")."""
    subject = re.sub(r"^An? ", "the ", kind.noun).lower()
    if open_files or (isinstance(exc, OSError) and exc.errno in TOO_MANY_OPEN_FILES):
        return (f"The server has too many open files, so {subject} did not start. Ask the "
                "administrator to check the open-file limit, then try again.")
    if lock_check:
        return (f"The server could not check the GPU lock, so {subject} did not start. Ask "
                "the administrator to check the service log for the cause, then try again.")
    return (f"The server could not start the process for {subject}. Ask the administrator "
            "to check the service log for the cause, then try again.")


def refusal_logged(exc: OSError, verb: str, what: str) -> tuple[str, str]:
    """**A step the system refused before a job started, said by its class** (N3, BACKLOG
    122; Codex's R9 review of 2026-12-20): `exc`'s class in our words for the refused
    `verb` and its next step for the administrator (`system_refusals.refused_words`), the
    caller saying the stage in its own subject, never the exception's text; `what` (the
    stage and its place, a path the service log may name) and the exception are written to
    the service log here, once, where it was caught."""
    said, step = system_refusals.refused_words(exc, verb)
    logger.warning("%s (%s).", what, said, exc_info=exc)
    return said, step


#: **The code a test run's start reads its inputs with**, loaded there on its first use
#: (`TestRunInputs.reports_dir`, `run_file_apart`): `start_test` loads it first, so a read
#: of it the system refuses is said at that stage (`_code_not_loaded`), never raised (N3,
#: BACKLOG 122; the probe of wt/s7, N3: the OSError escaped the start).
_TEST_START_MODULES: tuple[str, ...] = (
    "src.evaluation.protocols", "src.evaluation.cohort_registry", "src.utils.checkpoint_paths")


def _code_not_loaded(modules: Sequence[str], subject: str) -> str | None:
    """Why a start that checks its inputs with `modules` cannot go on, or None once each is
    loaded: a read of a module's code the system refused (N3, a module load), said by its
    class and next step (`refusal_logged`: the module and the exception in the service
    log). A module already loaded reads nothing again."""
    for name in modules:
        try:
            importlib.import_module(name)
        except OSError as exc:
            said, step = refusal_logged(exc, system_refusals.READ,
                                        f"The module {name} could not be loaded for {subject}")
            return f"The server could not load the code that checks {subject} ({said}). {step}"
    return None


def _manifest_unreadable(workspace: Path | None, exc: OSError) -> str:
    """Why a start whose read of `workspace`'s split_manifest.json the system refused
    did not start (N3, a manifest read): the class and the next step; the file and the
    exception in the service log. A manifest that is not one (its content) keeps the
    reader's own words."""
    from src.kg.artifacts import MANIFEST_FILENAME

    said, step = refusal_logged(exc, system_refusals.READ,
                                f"The dataset's {MANIFEST_FILENAME} in {workspace} cannot be read")
    return f"The dataset's {MANIFEST_FILENAME} cannot be read now ({said}). {step}"


#: **The data location a data job's staging is written for**, by kind, for the
#: kinds whose ended jobs' staging `TrainingManager.remove_leftovers` sweeps: the
#: write rule judges each removal by it (fix round 1, F5).
LEFTOVER_KEYS: Dict[str, str] = {"package_export": KEY_TRANSFER_DIR}

#: A line a job's own program prints, which ends a traceback the interpreter
#: printed, after its exception line (a message on more lines, a note;
#: `OutputTail`): a ``logging`` record in the formats the job scripts set
#: (`logger.job_logging`: ``%(asctime)s - %(name)s - %(levelname)s - `` or
#: ``%(levelname)s %(name)s: ``), or a job script's own line, its name first
#: (``measure_scorer: refused: …``). Exactly those, so a message's next line
#: that merely starts with a level word or a time ("ERROR: /srv/…") is still
#: the message's (the review of lane G, LR2G-TAIL-2).
_LEVEL = r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)"
_OWN_LINE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - [^\s]+ - " + _LEVEL + " - "
                       r"|" + _LEVEL + r" [\w.]+: "
                       r"|(?:" + "|".join(sorted({re.escape(Path(t.script).stem)
                                                  for t in JOB_TYPES.values()})) + r"): ")

#: Where a failed job's error message (`TrainingManager._failure_text`) puts the
#: tail of its output, after how its process ended.
LAST_OUTPUT = "\n\n--- Last output ---\n"
#: A frame line of a Python traceback (``  File "…", line 3, in …``).
_FRAME = re.compile(r'\s+File "')


def stored_output(job_id: str, message: Any) -> Any:
    """**A job's error message read back from its record, by the tail's one
    rule** (`OutputTail`). A data job's record stays on disk
    (`_end_data_job`), and one an older service wrote, before that rule
    (2026-12-08), may hold a raw traceback in its last output, which the
    record's readers showed: Datasets' "Not built: …" and its Why, a
    package's refusal and Sources' Why row (the recheck of the integration of
    LR2, RC-LEAK-2). Its lines are read again as the tail reads output: a
    traceback becomes its one line (`unexpected_output_line`: this job's id,
    the exception's type), the job's own lines before and after it stay. The
    kept output is its last lines, so it may begin inside a traceback (a
    frame, a chain's earlier exception): from the line after the job's last
    own line (`_OWN_LINE`) before the traceback's first mark, it is read as
    one. A message with no traceback in it, every one a later service
    writes, is returned as it is."""
    if not isinstance(message, str) or LAST_OUTPUT not in message:
        return message
    lead, _sep, tail = message.partition(LAST_OUTPUT)
    lines = tail.split("\n")
    marks = [at for at, line in enumerate(lines)
             if _HEAD.match(line) or _FRAME.match(line) or line.strip() in _CHAINED]
    if not marks:
        return message
    start = marks[0]
    while start > 0 and not _OWN_LINE.match(lines[start - 1]):
        start -= 1
    reader = OutputTail(job_id)
    kept = lines[:start] + reader.feed(TRACEBACK_HEAD)
    for line in lines[start:]:
        kept += reader.feed(line)
    return lead + LAST_OUTPUT + "\n".join(kept + reader.close())


#: What measure_scorer's exit statuses say, as its module docstring defines
#: them. Descriptive: whether a report was kept and registered is read from
#: the disk, never from these (`TrainingManager._test_outcome`).
_TEST_EXIT_MEANING = {
    0: "measured (with --record: registered, or already held)",
    1: "refused before anything was written, or measured but the report was not written, "
       "or the run failed after writing it; its output says which",
    2: "the command line was rejected",
    3: "measured, but not registered (the registration was refused, or the report was not "
       "as published); whether a report was kept: see the outcome",
}


#: Reads, for one report file, whether it was kept and whether it is
#: registered, from the disk: `reader(report_path, checkpoint=...,
#: expected_sha256=...)` returns a `registration.ReportState`. The runner's
#: is the registration's one public helper (`registration.report_state`); a
#: test may pass another.
ReportStateReader = Callable[..., Any]

#: The run's outcome file in its job directory (`measure_scorer.py --outcome`).
OUTCOME_FILE = "outcome.json"

#: A `ReportState` answer as the status's ``kept`` and ``registered`` give it:
#: True, False, or None for "cannot be checked".
_STATE_ANSWER = {"kept": True, "registered": True, "not_kept": False,
                 "not_registered": False, "cannot_be_checked": None}


def _registration_report_state(report: Path, **kwargs: Any) -> Any:
    """`src.evaluation.registration.report_state`, imported when a test run
    ends rather than when the runner is."""
    from src.evaluation.registration import report_state

    return report_state(report, **kwargs)


def _remove(path: Path) -> None:
    """Remove a file a job owned, or a directory it made (its job directory)."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Data jobs: ids, records and the paths a job owns (INTERFACE_SPEC §2.7)
# ---------------------------------------------------------------------------
def _new_job_id(kind: str) -> str:
    """``<kind>-<YYYYmmdd>-<HHMMSS>-<6 hex>``, the time in UTC, as every job
    of this runner is named."""
    return f"{kind}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _utc(moment: Optional[datetime]) -> Optional[str]:
    """A time as a record and a data job's status give it (``…Z``); a naive
    time is this host's local time, as `datetime.now()` gives it."""
    if moment is None:
        return None
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_record(path: Path, record: Mapping[str, Any]) -> None:
    """The record written whole (`write_json_atomic`, 0600, its directory 0700)."""
    write_json_atomic(path, dict(record), file_mode=RECORD_FILE_MODE)


def _plain(value: Mapping[str, Any]) -> Dict[str, Any]:
    """A copy of `value`, a job's inputs, once it is known to be plain data
    a record can hold (JSON, no NaN), or ValueError naming why not."""
    if not isinstance(value, Mapping):
        raise ValueError("the job's inputs are not a mapping")
    try:
        json.dumps(dict(value), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"the job's inputs are not plain data ({exc})") from None
    return copy.deepcopy(dict(value))


def _resolved(path: Any) -> Optional[Path]:
    try:
        return Path(path).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _owned_path_problem(path: Any, job_id: str, inputs: Mapping[str, Any]) -> Optional[str]:
    """Why `path` is not one job `job_id` may own, or None. **The removal
    rule** (§2.7): an absolute path whose name contains the job id, and
    whose parent is an `INCOMING` directory, or the workspaces root recorded
    in the job's own `inputs` (`INPUTS_WORKSPACES_ROOT`), compared by
    resolved path. The setting as it reads now is never the judge, so an
    Apply between a job's start and its end changes nothing about what is
    removed."""
    if not isinstance(path, (str, Path)) or not Path(path).is_absolute():
        return f"{path!r} is not an absolute path"
    path = Path(path)
    if job_id not in path.name:
        return f"{path} does not carry the job id {job_id} in its name"
    if path.parent.name == INCOMING:
        return None
    root = inputs.get(INPUTS_WORKSPACES_ROOT)
    if isinstance(root, str) and Path(root).is_absolute():
        parent, recorded = _resolved(path.parent), _resolved(root)
        if parent is not None and parent == recorded:
            return None
    return (f"{path} lies neither in a {INCOMING} directory nor directly in the workspaces "
            f"root the job records ({INPUTS_WORKSPACES_ROOT})")


def _remove_owned(paths: Sequence[Any], job_id: str, inputs: Mapping[str, Any]) -> None:
    """Remove each path the job owned that the removal rule admits; one it
    does not admit (a record edited by hand) is left, and said."""
    for path in paths:
        problem = _owned_path_problem(path, job_id, inputs)
        if problem:
            logger.warning("Job %s: an owned path is not removed: %s.", job_id, problem)
            continue
        _remove(Path(path))


def _process_identity(pid: Any) -> Optional[str]:
    """A token that tells process `pid` from a later process given the same
    pid (Linux: the boot's id and the process's start time, in clock ticks
    since boot), or None where it cannot be read. A record keeps its owner's,
    so a service whose pid was given to another process after a reboot is
    still seen as gone."""
    if not sys.platform.startswith("linux") or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        with open("/proc/sys/kernel/random/boot_id", "rb") as handle:
            boot = handle.read().strip().decode("ascii")
        with open(f"/proc/{pid}/stat", "rb") as handle:
            fields = handle.read().rsplit(b")", 1)[1].split()
        return f"{boot}/{int(fields[19])}"
    except (OSError, IndexError, ValueError, UnicodeDecodeError):
        return None


def _process_alive(pid: Any) -> bool:
    """Whether process `pid` is there and has not ended (on Linux a zombie
    has ended)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # another account's process: it is there
    except OSError:
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                state = handle.read().rsplit(b")", 1)[1].split()[0]
            return state not in (b"Z", b"X")
        except (OSError, IndexError):
            return False
    return True


def _owner_gone(record: Mapping[str, Any]) -> bool:
    """Whether the service that owned `record` is gone: its pid is not alive,
    or it is alive and is another process than the one that wrote the record
    (its identity differs: the pid was reused). This process's own records
    are never gone."""
    pid, identity = record.get("owner_pid"), record.get("owner_identity")
    now = _process_identity(pid) if isinstance(identity, str) else None
    if pid == os.getpid():
        return now is not None and now != identity
    if not _process_alive(pid):
        return True
    return now is not None and now != identity


class EvidenceChoice(NamedTuple):
    """The R10 evidence a test run is given, chosen once by its version's data
    kind (`evidence_choice`). `dirs` are the evidence directories passed as
    `--training-evidence`; `problem` is why the evidence setting refuses a
    start and `note` its remark that turns nothing off (both a supplied
    version's only); `not_applicable` is why no evidence applies, for a
    version of another kind (`protocols.training_evidence_refusal`), None
    for a supplied one."""

    dirs: Tuple[Path, ...] = ()
    problem: Optional[str] = None
    note: Optional[str] = None
    not_applicable: Optional[str] = None


def evidence_choice(version_kind: Any, setting: Any = None, *,
                    environ: Optional[Mapping[str, str]] = None) -> EvidenceChoice:
    """**The one R10 evidence choice of a test run, by its version's data
    kind** (research comparison Stage 7), which the Test page's Start and the
    probe build their `TestRunInputs` with and the page's Start check and R10
    row show. A supplied cohort version takes the evidence directories of the
    evidence setting (`setting`, read now from `environ` when None:
    `server_settings.training_evidence_dirs`), and a refused setting refuses
    its start. A version of any other kind (a KG edge set, a generated split)
    takes none: the setting is neither read nor required, and
    `not_applicable` says why (`protocols.training_evidence_refusal`), as
    the command line refuses `--training-evidence` for it.
    `TestRunInputs.reports_dir` refuses inputs that carry directories for it.

    Args:
        version_kind: the listed version's kind (`CohortVersionItem.kind`).
        setting: the evidence setting as read (a `server_settings.Setting`,
            or any value with its `value`, `problem` and `note`).
    """
    from src.evaluation import protocols

    why = protocols.training_evidence_refusal(version_kind)
    if why is not None:
        return EvidenceChoice(not_applicable=why)
    if setting is None:
        from src.config import server_settings

        setting = server_settings.training_evidence_dirs(environ)
    return EvidenceChoice(tuple(setting.value or ()), setting.problem, setting.note)


@dataclass(frozen=True)
class TestRunInputs:
    """A test run's inputs, every one taken from the server's lists and
    settings, never from a request (D8: server-side lists only).

    The caller resolves a request's names through those lists (WP1): the
    registry from its setting, the version by label with its `cohort.json`
    digest, `version_kind` and `version_counts` (that listing's `kind` and
    `counts`), the workspace by name under the workspace root, the checkpoint
    by name and digest from that workspace's listing, `learning_stage`, `task`
    and `capabilities` from the same listing's model record (`task` is the
    model's task head, None for none; `capabilities` its capability
    description, which the protocol is judged by), the evidence directories
    by the one choice by the version's kind (`evidence_choice`: the
    setting's for a supplied version, none for any other kind). `protocol`,
    `record` and `deterministic` are the operator's choices: `protocol` is
    the evaluation protocol asked (`--mode`), one `src.evaluation.protocols`
    admits for that model and version, and it need not be the model's task.
    The run judges it again on the bytes it reads. Nothing else is chosen:
    the batch size is the CLI's default and the device the deployment's (D5).
    """

    __test__ = False  # a dataclass, not a pytest test class, whatever its name says

    registry: Path
    version_label: str
    version_sha256: str
    workspace: Path
    checkpoint: Path
    checkpoint_sha256: str
    protocol: str
    learning_stage: Optional[str]
    task: Optional[str]
    capabilities: Optional[Mapping[str, Any]]
    version_kind: Optional[str]
    version_counts: Optional[Mapping[str, Any]]
    evidence_dirs: Tuple[Path, ...] = ()
    record: bool = False
    deterministic: bool = False

    def reports_dir(self) -> Path:
        """The version's report store directory, after the measurement asked
        is judged and the inputs' shape is checked. The run checks the files
        themselves when it reads them.

        Raises:
            ValueError: the reason `src.evaluation.protocols.refusal` gives
                for the protocol asked on the listed model's capabilities and
                the listed version (a name that is not a protocol, a model it
                does not take, or a version of a kind it does not measure or
                that lacks what it needs), evidence directories for a version
                of a kind that takes none (`evidence_choice`, the command
                line's refusal of `--training-evidence`, said before a process
                is started), a digest that is not a full SHA-256, a path that
                is not absolute, or a registry or label the registry's rules
                refuse; or the report, or with `record` the evaluation record,
                would be written where Settings would not allow its folder (the
                write rule, `server_settings.KeptApart`).
        """
        from src.evaluation import cohort_registry, protocols

        why = protocols.refusal(self.protocol, self.capabilities, self.version_kind,
                                self.version_counts)
        if why:
            raise ValueError(why)
        if self.evidence_dirs:
            why = protocols.training_evidence_refusal(self.version_kind)
            if why:
                raise ValueError(f"{why} A test run on it is given no evidence directory.")
        for name, digest in (("checkpoint", self.checkpoint_sha256),
                             ("cohort version", self.version_sha256)):
            if not (isinstance(digest, str) and _SHA256.fullmatch(digest)):
                raise ValueError(f"The {name} digest {digest!r} is not a full SHA-256 "
                                 "hexdigest.")
        paths = [("workspace", self.workspace), ("checkpoint", self.checkpoint),
                 *(("evidence directory", d) for d in self.evidence_dirs)]
        for name, path in paths:
            if not Path(path).is_absolute():
                raise ValueError(f"The {name} {path} is not an absolute path, as the "
                                 "server's lists give it.")
        root = cohort_registry.validate_registry(self.registry)
        label = cohort_registry.validate_label(self.version_label)
        reports = root / cohort_registry.VERSIONS_DIR / label / cohort_registry.REPORTS_DIR
        # The write rule (2026-12-16), before a process is started: the report in
        # the registry, and with `record` the evaluation record beside the
        # checkpoint, only where Settings would allow their folders (BACKLOG 109).
        server_settings.write_apart(KEY_REGISTRY, reports, what="The test report")
        if self.record:
            from src.utils.checkpoint_paths import run_file_apart

            run_file_apart(self.checkpoint, what="The evaluation record beside the checkpoint")
        return reports

    def summary(self) -> Dict[str, Any]:
        """The inputs as a status shows them."""
        return {
            "registry": str(self.registry),
            "version_label": self.version_label,
            "version_sha256": self.version_sha256,
            "workspace": str(self.workspace),
            "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
            "protocol": self.protocol,
            "learning_stage": self.learning_stage,
            "task": self.task,
            "version_kind": self.version_kind,
            "evidence_dirs": [str(d) for d in self.evidence_dirs],
            "record": bool(self.record),
            "deterministic": bool(self.deterministic),
        }


@dataclass(frozen=True)
class FinetuneInputs:
    """A Fine-tune start (README §1, §8): one to three tasks from one base
    checkpoint, each an independent child run, in order (contract §9.3
    hazard 6). `settings` are the training settings the caller sets for every
    child, each one every chosen task reads (`src.config.recipe`); the task's
    recipe fills the rest. `expected_parent_sha256` is the digest the caller
    showed: the start reads the parent against it, and every child is bound
    to the digest of that read."""

    data_dir: str
    finetune_from: str
    tasks: Tuple[str, ...]
    expected_parent_sha256: Optional[str] = None
    device: str = "auto"
    run_name: str = ""
    settings: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class _Child:
    """One task of a Fine-tune start: queued, then its own training job
    (running, stopping, completed, failed, stopped), or never started
    (cancelled by a stop or because the start's first child could not start,
    or refused when the slot would not take it)."""

    task: str
    status: str = "queued"
    job_id: Optional[str] = None
    run_dir: Optional[str] = None
    error: Optional[str] = None

    def describe(self) -> Dict[str, Any]:
        return {"task": self.task, "status": self.status, "job_id": self.job_id,
                "run_dir": self.run_dir, "error": self.error}


@dataclass
class _Finetune:
    """The ordered children of one Fine-tune start, held by the runner (no
    second queue, slot or lock): each started when the one before has ended."""

    inputs: FinetuneInputs
    parent_sha256: str
    encoder: str
    children: List[_Child]
    expected_dataset_fingerprint: Optional[str] = None
    cancelled: bool = False

    def queued(self) -> List[_Child]:
        return [child for child in self.children if child.status == "queued"]

    def end_queued(self, status: str, why: str) -> None:
        for child in self.queued():
            child.status, child.error = status, why

    def describe(self) -> Dict[str, Any]:
        """The start as the status shows it: its parent, the settings it gave
        every child (`FinetuneInputs.settings`, as the start was checked with
        them; the task's recipe filled the rest), its tasks and each child."""
        return {"parent": str(self.inputs.finetune_from), "parent_sha256": self.parent_sha256,
                "settings": copy.deepcopy(dict(self.inputs.settings)),
                "tasks": list(self.inputs.tasks), "cancelled": self.cancelled,
                "children": [child.describe() for child in self.children]}


#: Why a start that names no workspace is refused (DLU, 2026-12-09): until then
#: an empty ``data_dir`` was read as the repository's data/workspaces/default.
NO_WORKSPACE = "The request names no workspace (data_dir), and none is assumed."


def workspace_problem(data_dir: Any) -> Optional[str]:
    """`NO_WORKSPACE` when `data_dir` names no workspace (absent, not text, or
    blank), else None: the one check of every start's workspace
    (`TrainingManager.workspace_path` raises it)."""
    return NO_WORKSPACE if not isinstance(data_dir, str) or not data_dir.strip() else None


#: What a new model bundle run's configuration may name besides the settings
#: it reads (`run_plan.new_run_settings`, the model spec among them; README
#: §1, BACKLOG 54): where and how it runs, and its stage.
_NEW_RUN_KEYS = frozenset({"data_dir", "run_name", "run_dir", "device", "compile",
                           "learning_stage"})
#: What names a new run besides its stage, judged by its identity check
#: (`run_plan.new_run_identity_problem`), never as a setting.
_NEW_RUN_IDENTITY = frozenset({"task", "finetune_from"})


def _task_words(tasks: Sequence[str]) -> str:
    """Tasks as every page names them (`caveats.TASK_NAMES`): "Gene", "Gene and
    Patients-like-me", "Disease, Gene and Patients-like-me"."""
    from src.evaluation.caveats import TASK_NAMES, task_list_text

    return task_list_text([TASK_NAMES.get(task, task) for task in tasks])


def _read_spec(data: Any) -> Tuple[Any, Optional[str]]:
    """A model spec given as plain data (a start's `model_spec`), read
    strictly and validated (`ModelSpec.from_dict`), and None; or None and why
    it cannot be read."""
    from src.models.bundle.spec import ModelSpec, SpecError

    try:
        return ModelSpec.from_dict(data).validate(), None
    except (SpecError, TypeError, ValueError, KeyError, AttributeError) as exc:
        return None, f"The model_spec cannot be read: {exc}"


def _new_bundle_run(config: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """A new run asked of `start_training` (no `resume_from`, no
    `branch_from`): ``(encoder
    kind, None)``, the run layout key it is filed under (its model spec's
    encoder kind, the reference recipe's when the request names no spec), or
    ``(None, why not)``, decided before anything is read or written. A request
    without a learning stage is refused: every run is a model bundle stage.

    Only a base starts here: a finetune is a Fine-tune start's
    (`start_finetune`, one child per task from a base). A base has no task
    and no finetune parent, judged by the one check of a new run's stage and
    task, which the training process makes too
    (`run_plan.new_run_identity_problem`; a null task is no task). Its other
    keys are the settings a base reads (`run_plan.new_run_settings("base")`)
    and `_NEW_RUN_KEYS`, judged by the one check of a new run's settings, which
    the training process makes too (`run_plan.new_run_problem`: each value
    one its field spec takes, the rules across settings holding), its model
    spec a base's (`run_spec_problem`), and its hop list one number per hop
    the spec's encoder declares (`hops_problem`, on the list the run samples,
    `run_plan.new_run_hops`: the recipe's when it names none; GATv2: one per
    layer), so a spec whose encoder this build
    cannot build or sample is refused here too; a setting outside them is
    refused, never passed on for the process to refuse."""
    from src.models.bundle.spec import hops_problem, reference_spec, run_spec_problem
    from src.utils.run_plan import new_run_hops, new_run_identity_problem, new_run_problem

    stage = config.get("learning_stage")
    if stage is None:
        return None, ('A new run names its learning stage: learning_stage "base" (a '
                      "finetune is a Fine-tune start).")
    if stage == "finetune":
        return None, ("A finetune is started as a Fine-tune start (one child per task, from a "
                      "base: POST /api/v1/training/finetune), not as a training run.")
    if stage != "base":
        return None, f"{stage!r} is not a learning stage a new run starts; a new run is a base."
    settings = {name: value for name, value in config.items()
                if name not in _NEW_RUN_KEYS | _NEW_RUN_IDENTITY}
    problem = (new_run_identity_problem("base", config.get("task"), config.get("finetune_from"))
               or new_run_problem("base", (None,), settings))
    if problem:
        return None, problem
    if config.get("model_spec") is None:
        spec = reference_spec("base")
    else:
        spec, problem = _read_spec(config["model_spec"])
        if problem is None:
            problem = run_spec_problem(spec, "base", None)
        if problem:
            return None, f"{problem}."
    problem = hops_problem(new_run_hops("base", None, settings), spec.encoder)
    if problem:
        return None, problem
    return spec.encoder.kind, None


def _finetune_base_problem(settings: Mapping[str, Any], tasks: Sequence[str],
                           base: Any) -> Optional[str]:
    """Why a Fine-tune start's `settings` contradict its base, the model
    record `base` (the start's one read of the parent), for one of its
    `tasks`, or None (decision S4): what each child's process checks against
    its base (`train_model.train`), checked here before any child starts,
    through the same functions and in the same order:

    - a stated model spec (one task's; `start_finetune` refuses one for
      several) of the finetune stage and task, its graph side the base's
      (`run_spec_problem`);
    - each child's hop list, the one stated or its task's reference, one
      number per hop of the base's encoder (`hops_problem`; the list by
      `run_plan.new_run_hops`, as the process fills it);
    - a stated split seed, the base's (`finetune_split_seed_problem`)."""
    from src.models.bundle.spec import hops_problem, run_spec_problem
    from src.utils.run_plan import finetune_split_seed_problem, new_run_hops

    encoder = base.model_spec.encoder
    if settings.get("model_spec") is not None:
        spec, problem = _read_spec(settings["model_spec"])
        if problem is None:
            problem = run_spec_problem(spec, "finetune", tasks[0], base=base.model_spec)
        if problem:
            return f"{problem}."
    for task in tasks:
        hops = new_run_hops("finetune", task, settings)
        problem = hops_problem(hops, encoder)
        if problem:
            whose = "stated" if "num_neighbors" in settings else "its task's reference"
            return (f"The {_task_words([task])} child's hop list {hops} ({whose}) does not fit "
                    f"its base's encoder: {problem}")
    if "split_seed" in settings:
        problem = finetune_split_seed_problem(settings["split_seed"], base.data_roles.get("split"))
        if problem:
            return f"{problem}."
    return None


def _zero_rate_groups(record: Mapping[str, Any]) -> Optional[List[int]]:
    """`run_plan.zero_rate_groups` of a checkpoint record a preview read: None
    when it records no optimizer rates (a weights-only file), or when they are
    not numbers in groups, so an unknown is never "no group at 0"."""
    from src.utils.run_plan import zero_rate_groups

    try:
        return zero_rate_groups(record)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _training_device(requested: Any) -> Tuple[Optional[str], Optional[str]]:
    """The device a start's runs train on, ``(device, None)``, or ``(None,
    why not)``: **the rule the training process resolves its device by**
    (`training_device.resolve_training_device`; decision S4), asked by every
    start before anything is read or spawned (a new base, a continuation, a
    branch, a Fine-tune start), so a device this host cannot give is refused
    and nothing is started: in a request's words, its field named Device as
    a page and an HTTP request name it, never the command line's flag
    (`TrainingDeviceUnavailable.words`; UI ledger R-32). The request keeps
    the device as asked; the run records it beside the one in effect."""
    from src.utils.training_device import TrainingDeviceUnavailable, resolve_training_device

    try:
        return resolve_training_device(str(requested)), None
    except TrainingDeviceUnavailable as exc:
        return None, f"{exc.words} Nothing was started."


#: **A test run's refusal of a deployment device it cannot take**
#: (`deployment_device`; ``{device}`` the value, ``{outcome}`` " Nothing was
#: started." at a start, nothing on the page): what is wrong and what an
#: operator can do in plain words, the variable and the CLI's flag only in
#: the trailing Ref (the WebUI skill's §5), as `TEST_DEVICE_UNAVAILABLE` says
#: a device this host cannot give.
TEST_DEVICE_NOT_TAKEN = (
    "Test runs measure on this service's device, {device}, and a test run takes only auto, "
    "cuda or cpu. The Test page has no Device of its own: start the service again with one "
    "of those devices (Settings › Stop service).{outcome} "
    "Ref: SHEPHERD_DEVICE={device}; scripts/measure_scorer.py --device (deployment guide §4.8)")


class DeploymentDeviceNotTaken(ValueError):
    """`deployment_device`'s refusal of `device`, a value a test run cannot
    take: its words on the page (``str``) and at a start (`words`)."""

    def __init__(self, device: str) -> None:
        self.device = device
        super().__init__(self.words())

    def words(self, outcome: str = "") -> str:
        """The refusal, `outcome` (" Nothing was started.") before its Ref."""
        return TEST_DEVICE_NOT_TAKEN.format(device=self.device, outcome=outcome)


def deployment_device() -> Optional[str]:
    """The device a test run is given: the deployment's (D5), `SHEPHERD_DEVICE`
    as the served pipeline reads it (`requested_serving_device`). None leaves
    the CLI's own `auto`, which requires CUDA.

    Raises:
        DeploymentDeviceNotTaken: a value `measure_scorer.py --device` does
            not take (`cuda:1`, say), so the deployment's device cannot be
            passed on (`TEST_DEVICE_NOT_TAKEN`; a ValueError).
    """
    value = requested_serving_device(None)
    if value is None or value == "auto":
        return None
    if value in ("cuda", "cpu"):
        return value
    raise DeploymentDeviceNotTaken(value)


#: **A test run's refusal on a server with no usable GPU**
#: (`measurement_device_refusal`; ``{outcome}`` " Nothing was started." at a
#: start, nothing on a page): the consequence first, the development route
#: only in the trailing Ref (the WebUI skill's §5; BACKLOG 84, the owner's B of
#: 2026-12-01). It used to tell an operator to stop the service and start it
#: with the CPU device, which the GUI cannot do and the owner's principle
#: rejects: a server that measures has a GPU, and the CPU is for development
#: only, never a GUI choice.
TEST_DEVICE_UNAVAILABLE = (f"{NO_USABLE_GPU}, so tests cannot run here.{{outcome}} "
                           f"Ref: {DEVELOPMENT_DEVICE_REF}")


def measurement_device_refusal(device: Optional[str], outcome: str = "") -> Optional[str]:
    """Why a test run cannot measure on the deployment's `device` (None:
    `auto`, as `deployment_device` gives it) on this host, or None: **the
    rule every start resolves its device by** (`resolve_training_device`, as
    `_training_device` asks it for a training start; a measurement's own
    `--device` resolves alike, auto meaning CUDA and refused without it).
    **The one check** (BACKLOG 84): `start_test` asks it before anything is
    listed, made or spawned, with `outcome` " Nothing was started."; the Test
    page asks it once per drawing (`test_page.read_page`), so Start is dimmed
    before any click. T08 flow: a test start on a host without CUDA and no
    device set was spawned and failed ("Process exited with code 1"), its
    reason only in the run's output."""
    from src.utils.training_device import TrainingDeviceUnavailable, resolve_training_device

    try:
        resolve_training_device(device or "auto")
    except TrainingDeviceUnavailable:
        return TEST_DEVICE_UNAVAILABLE.format(outcome=outcome)
    return None


def build_test_argv(inputs: TestRunInputs, device: Optional[str], outcome: Path) -> List[str]:
    """measure_scorer's command line for a test run, from `inputs` only, and
    `outcome`, the new file in the job's own directory where the run says what
    it published (`--outcome`).

    `--mode` is the protocol asked (`inputs.protocol`), which `reports_dir()`
    has judged on the listed record and version before any start; the run
    judges it again on the bytes it reads. The expected digests make the run
    refuse before measuring when the checkpoint or the version it reads is
    not the one chosen. `--batch-size` is not passed: the CLI's default stays
    its one definition.
    """
    argv = [
        sys.executable, str(PROJECT_ROOT / JOB_TYPES["test"].script),
        "--mode", inputs.protocol,
        "--checkpoint", str(inputs.checkpoint),
        "--data-dir", str(inputs.workspace),
        "--cohort", inputs.version_label,
        "--registry", str(inputs.registry),
        "--expect-checkpoint-sha256", inputs.checkpoint_sha256,
        "--expect-version-sha256", inputs.version_sha256,
        "--outcome", str(outcome),
    ]
    for directory in inputs.evidence_dirs:
        argv += ["--training-evidence", str(directory)]
    if device is not None:
        argv += ["--device", device]
    if inputs.record:
        argv.append("--record")
    if inputs.deterministic:
        argv.append("--deterministic")
    return argv


@dataclass(eq=False)
class _Job:
    """One job: its own process, which only its own monitor and stop touch."""

    kind: JobType
    job_id: str
    started: datetime
    process: Optional[subprocess.Popen] = None
    status: str = "running"
    stop_requested: bool = False
    #: The last signal a stop had to send: SIGINT, SIGTERM or SIGKILL.
    stop_signal: Optional[str] = None
    exit_code: Optional[int] = None
    ended: Optional[datetime] = None
    error_message: Optional[str] = None
    #: What the job was given, as its status shows it.
    inputs: Dict[str, Any] = field(default_factory=dict)
    #: What it left (a test run's report, read from the disk once it ended).
    outcome: Optional[Dict[str, Any]] = None
    log: Deque[str] = field(default_factory=lambda: deque(maxlen=LOG_TAIL_LINES))
    log_lock: threading.Lock = field(default_factory=threading.Lock)
    #: Files the job owns and removes when it ends (training's temp YAML, a
    #: test run's job directory).
    cleanup: List[Path] = field(default_factory=list)
    #: A training job's own run directory, where its snapshot is read after a
    #: stop (never the run directory of a job started since); None for one
    #: whose process could not start (nothing claimed it).
    run_dir: Optional[Path] = None
    #: A training job's own request (its configuration, with its run
    #: directory), which its status shows: never the request of a job started
    #: before it (BACKLOG 117).
    config: Optional[Dict[str, Any]] = None
    #: The report store listed before launch (test runs).
    reports_dir: Optional[Path] = None
    reports_before: Set[str] = field(default_factory=set)
    #: Where a test run writes its outcome (`--outcome`), in its job directory.
    outcome_path: Optional[Path] = None
    #: The process group the job leads (its main process's pid), which a stop's
    #: SIGTERM and SIGKILL and the monitor's cleanup reach; None on Windows and
    #: for a process that does not lead one (`_job_group`).
    group: Optional[int] = None
    #: The finetune child this training job runs (`start_finetune`), if any.
    child: Optional["_Child"] = None
    #: A data job's: the paths it owns (its staging), removed after any end
    #: but completed by the removal rule (`_owned_path_problem`), its
    #: progress file (`--progress-file`), the progress read once it ended,
    #: and its record (None when the runner keeps none).
    owned_paths: List[Path] = field(default_factory=list)
    progress_path: Optional[Path] = None
    progress: Optional[Dict[str, Any]] = None
    record_path: Optional[Path] = None
    done: threading.Event = field(default_factory=threading.Event)

    def tail(self, n: Optional[int] = None) -> List[str]:
        with self.log_lock:
            lines = list(self.log)
        return lines if n is None else lines[-n:]


def _report_names(reports: Path) -> Set[str]:
    """The run directories in a version's report store; none before the first
    report (`create_report_dir` makes `reports/`)."""
    try:
        return set(os.listdir(reports))
    except FileNotFoundError:
        return set()


def _ledger_dir(job: _Job) -> Path:
    """Where a test run's registration writes: the checkpoint's ledger is in
    the directory of the checkpoint's resolved path (M4 decision 15, the rule
    src/evaluation/registration.py files by)."""
    checkpoint = Path(job.inputs["checkpoint"])
    try:
        return checkpoint.resolve().parent
    except (OSError, RuntimeError):
        return checkpoint.parent


def _recorded_dataset(record: Any) -> Optional[str]:
    """The dataset fingerprint a checkpoint record names
    (``training_input_digests["split_manifest"]``, as the shared listing reads
    it, `checkpoint_paths.read_run_checkpoints`), or None."""
    digests = record.get("training_input_digests") if isinstance(record, dict) else None
    value = digests.get("split_manifest") if isinstance(digests, dict) else None
    return value if isinstance(value, str) and _SHA256.fullmatch(value) else None


def _count(value: Any) -> bool:
    """A whole number of zero or more (an epoch index or count as a log or a
    record holds it), never a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _run_position(reading: dict[str, Any]) -> tuple[int, ...] | None:
    """Where progress `reading` stands in its run, as `MetricsLogger` writes
    them in order: "initializing", then "training" by epoch and batch, then
    "completed"; None when it cannot be placed."""
    phase = reading.get("phase")
    if phase == "initializing":
        return (0,)
    if phase == "completed":
        return (2,)
    epoch, batch = reading.get("epoch"), reading.get("batch")
    if phase == "training" and _count(epoch) and _count(batch):
        return (1, epoch, batch)
    return None


def _written_before(reading: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether progress `reading` of one job was written before `other`, by
    where each stands in the run (BACKLOG 117, fix round 2, N2), never by its
    wall-clock ``timestamp``, which a clock step back reorders (N5); False when
    either cannot be placed."""
    mine, theirs = _run_position(reading), _run_position(other)
    return mine is not None and theirs is not None and mine < theirs


def _signal_name(returncode: int) -> str:
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return f"signal {-returncode}"


@contextlib.contextmanager
def _started_with_sigint_held() -> Iterator[None]:
    """A test run's process, and a data job's, is started with SIGINT
    blocked (POSIX): a child inherits its parent thread's signal mask through
    fork and exec, so this thread blocks it only while the process is
    started. A cancel's SIGINT that arrives while the interpreter still starts
    (importing `site`, before the program's first line runs) then stays
    pending, instead of ending the start with an ordinary exit status (Python
    turns it into a KeyboardInterrupt there and exits 1 or 2, which
    `_ended_by_stop` and `_data_ended_by_stop` must read as the job's own
    ending). The program unblocks it once its cancel handling is in place,
    and the pending SIGINT is taken there: measure_scorer once its handler is
    installed, a data job's child when it builds its `JobProgress`
    (`src.utils.job_progress`). Elsewhere (Windows: the stop is
    CTRL_BREAK_EVENT) nothing is blocked."""
    if not hasattr(signal, "pthread_sigmask"):
        yield
        return
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


# ---------------------------------------------------------------------------
# A job's process group (P2-3)
# ---------------------------------------------------------------------------
def _job_group(process: Any) -> Optional[int]:
    """The process group `process` leads, or None.

    Its pid, for a process this module started on POSIX (`process_group=0`:
    the child set its group before it ran anything, so every process it forks
    is in it), once `getpgid` confirms that it leads the group. None on
    Windows, for a stand-in that is not a `Popen`, and for a pid of 0 or 1:
    `killpg(1, sig)` is `kill(-1, sig)`, every process this account may
    signal, and `killpg(0, sig)` the backend's own group, so neither is ever
    a job's."""
    if sys.platform == "win32" or not isinstance(process, _POPEN):
        return None
    pid = process.pid
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return None
    try:
        leads = os.getpgid(pid) == pid
    except OSError:
        leads = False
    if not leads:
        logger.warning("Job process %s does not lead a process group of its own; a stop "
                       "reaches it alone.", pid)
        return None
    return pid


def _signal_group(group: int, sig: int) -> bool:
    """`sig` to every process of the job's group; False when none is left.

    The group's id is the job's own pid, which the system does not give to
    another process while any process of the group remains (the main process
    included, until it is waited for), so this reaches no other job and never
    the backend."""
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    return True


def _live_member(group: int) -> bool:
    """Linux: whether a process of `group` is neither a zombie nor dead, read
    from `/proc/<pid>/stat` (its state, and its process group, the fifth
    field). A zombie holds no descriptor, so not the GPU lock, and one adopted
    by a reaper that never reaps (a container whose PID 1 does not wait, say)
    would otherwise keep the slot forever. True when /proc cannot be listed:
    the group signal said a process is there."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return True
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as stat:
                fields = stat.read().rsplit(b")", 1)[1].split()
            if int(fields[2]) == group and fields[0] not in (b"Z", b"X"):
                return True
        except (OSError, IndexError, ValueError):
            continue
    return False


def _reap_group(group: int) -> None:
    """Reap the zombies of `group` that are this process's children, without
    waiting for a member that has not ended."""
    while True:
        try:
            pid, _ = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:  # no child of this process is in the group
            return
        if pid == 0:
            return


def _group_left(group: int) -> bool:
    """Whether a process of the job's group remains. **Only once its main
    process has been waited for** (by `Popen.wait`): this reaps the group's
    zombies that are this process's children, and the main process is one
    until then, whose exit status `Popen` must read itself.

    The zombies reaped are the group's processes this process adopted: one
    orphaned by the job's end is adopted by PID 1 or the nearest subreaper,
    and when that is this backend (PID 1 of a container without an init, say)
    nothing else would ever reap it. Only this group's are waited for, never
    another job's or the backend's own children. Then the group is asked
    (`killpg(group, 0)`), and on Linux only a member that is not a zombie
    counts (`_live_member`); elsewhere every member answering does. When none
    is left on Linux, the group's zombies are reaped once more before the
    answer: a member that ended after the first reap and before it was read
    (an adopted worker still exiting at the reap) is a zombie of this process
    the answer counts as gone, and no later call would come to reap it."""
    _reap_group(group)
    if not _signal_group(group, 0):
        return False
    if not sys.platform.startswith("linux"):
        return True
    if _live_member(group):
        return True
    _reap_group(group)
    return False


class TrainingManager:
    """
    The one job runner: training and test runs, one GPU job at a time, and
    data jobs, one at a time in their own slot.

    Thread-safe singleton designed to be shared across API routes
    and Gradio event handlers in the same FastAPI process.
    """

    def __init__(self, report_state: Optional[ReportStateReader] = None):
        self._lock = threading.Lock()
        #: The job holding each slot, until its monitor has finished.
        self._slots: Dict[str, Optional[_Job]] = dict.fromkeys(RESOURCES)
        #: Where data jobs' records are kept, once the service opened them
        #: (`open_records`); None keeps none (tests and the probe).
        self._records: Optional[Path] = None
        #: Who closed the slot, None while it is open: `CLOSED_BY_STOP` once
        #: the backend begins to stop (`close`), `CLOSED_BY_RESTART` while
        #: Restart Backend replaces the process (`close_if_idle`). No job starts
        #: while it is closed, whatever the request (P23-1).
        self._closed_by: Optional[str] = None
        #: A shutdown signal has arrived (`record_stop_signal`), recorded by
        #: the signal handler before the stop it starts has closed the slot;
        #: cleared at startup (`open`).
        self._stop_signalled = False
        #: The latest job of each type, kept after it ends.
        self._last: Dict[str, _Job] = {}
        self._report_state: ReportStateReader = report_state or _registration_report_state
        #: The last training request (as started, with its run directory).
        self._config: Optional[Dict[str, Any]] = None
        #: The latest Fine-tune start's children (`start_finetune`), shown
        #: with a job that is one of them, until another training start
        #: replaces it.
        self._finetune: Optional[_Finetune] = None

        #: The directory of the run started last (contract M3a-2). Named here
        #: and claimed by the training process once its inputs pass, so a
        #: refused run leaves nothing behind; its logs are read from inside it.
        self.run_dir: Optional[Path] = None
        self._snapshot_cache: Optional[tuple] = None
        #: The last valid progress reading `get_status` read, with whose it is
        #: (the job's id and run directory): kept for that job only, while a
        #: read finds the file missing or half-written (BACKLOG 117, D4).
        self._progress_kept: tuple[tuple[str | None, str], dict[str, Any]] | None = None

    @property
    def log_dir(self) -> Optional[Path]:
        """The logs of the run started last, or `None` before any."""
        from src.utils.checkpoint_paths import run_log_dir

        return run_log_dir(self.run_dir) if self.run_dir is not None else None

    @staticmethod
    def workspace_path(data_dir: str) -> Path:
        """A workspace path as the training process resolves it: relative to
        the project root, where the process runs. **A request names its
        workspace** (DLU, 2026-12-09): an empty one is refused
        (`NO_WORKSPACE`, a ValueError), never read as the repository's
        data/workspaces/default, which it was until then."""
        if not isinstance(data_dir, str) or not data_dir.strip():
            raise ValueError(NO_WORKSPACE)
        path = Path(data_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    # =========================================================================
    # The slots
    # =========================================================================

    def _status_locked(self, job_type: str) -> str:
        job = self._last.get(job_type)
        return job.status if job is not None else "idle"

    #: Every start's refusal once the slots are closed.
    STOPPING = "The backend is stopping; nothing was started."
    #: Who closed the slots (`_closed_by`): the backend's stop, or a restart.
    CLOSED_BY_STOP = "stop"
    CLOSED_BY_RESTART = "restart"

    def close(self) -> List[Dict[str, Any]]:
        """**Close the slots: the backend is stopping** (root-cause review,
        P23-1). From here on every start is refused, by whichever route it
        comes (`_slot_refusal_locked`), and the jobs holding a slot are
        returned (`running_jobs`), **read under the same lock acquisition**: a
        start either took its slot before this, and is among the jobs
        returned, which the caller stops (`end_running_jobs`), or comes after
        it and is refused. So no job can start while the backend waits for
        its connections to close, and none outlives it. `src.api.main` closes
        them once per shutdown (round 3 of the review fixes, P3-4): at the
        shutdown signal, or at the lifespan's end when no signal began the
        shutdown. **The stop owns the slots from then on**, also when a
        restart closed them first, so a failed exec does not open them again
        (`open`)."""
        with self._lock:
            self._closed_by = self.CLOSED_BY_STOP
            return self._running_locked()

    def close_if_idle(self) -> bool:
        """Close the slots for a restart only when **every slot** is idle and
        they are open, in one step under the lock; False, and the slots left
        as they are, when a job holds either or they are closed already (the
        backend is stopping, or another restart runs: verification of
        P23-1, T2-V2). Restart Backend and Stop service close them this way
        before they replace or stop the process, so a job started during
        their delay is either seen here or refused, never orphaned; a stop
        begun since is seen by the exec's own final check
        (`exec_if_closed_for_restart`)."""
        with self._lock:
            if any(job is not None for job in self._slots.values()) \
                    or self._closed_by is not None:
                return False
            self._closed_by = self.CLOSED_BY_RESTART
            return True

    def record_stop_signal(self) -> None:
        """**A shutdown signal has arrived**, recorded by the signal handler
        before anything else it does (round 3 of the review fixes, P3-3), so
        Restart Backend's exec is refused from that moment, also before the
        stop the signal starts has closed the slot. A plain store, never the
        lock: a signal handler runs in the main thread between two of that
        thread's bytecodes, and the thread may be holding the lock."""
        self._stop_signalled = True

    def exec_if_closed_for_restart(self, exec_image: Callable[[], None]) -> bool:
        """**Restart Backend's final check and its exec, one step under the
        lock** (round 3 of the review fixes, P3-3): `exec_image` runs, with
        the lock held, only while the restart still owns the closed slot
        (`close_if_idle`) and no shutdown signal has been recorded
        (`record_stop_signal`); False, and nothing run, otherwise. A `close`
        asked for meanwhile either came first, and the exec is refused, or
        waits on the lock until the process image is replaced. What no check
        can close: a signal whose handler had not recorded it when this check
        ran is lost with the old image. A failed exec raises out of here with
        the lock released (it is not reentrant), for the caller to open its
        own close again (`open(closed_by=CLOSED_BY_RESTART)`)."""
        with self._lock:
            if self._closed_by != self.CLOSED_BY_RESTART or self._stop_signalled:
                return False
            exec_image()
        return True

    def open(self, closed_by: Optional[str] = None) -> None:
        """Open the slots again. At the application's startup, whoever closed
        them (the runner is a process-wide singleton, which an in-process
        client's next lifespan reuses), and a shutdown signal recorded is
        forgotten. With `closed_by`, only while that closer still owns them:
        Restart Backend's failed exec passes `CLOSED_BY_RESTART`, so it
        reopens its own close and never a stop's that came meanwhile, and the
        process serves on."""
        with self._lock:
            if closed_by is None or self._closed_by == closed_by:
                self._closed_by = None
            if closed_by is None:
                self._stop_signalled = False

    def run_with_slots(self, action: Callable[[Callable[[str], Optional[str]]], T]) -> T:
        """Run `action` **under the runner's lock**, giving it `busy`: why a
        resource's slot is not free now (`busy(GPU)`, `busy(DATA)`: the slots
        closed, or a job running or stopping in it; `busy_reason`'s words),
        or None. While `action` runs no job starts, so a start either took
        its slot before, and `busy` names it, or comes after `action` has
        returned (UI-06: an Apply of saved settings,
        `data_locations.apply_saved`, gates each key on the resources it
        needs idle). `busy` raises ValueError for a resource that is not one
        of the runner's: an unknown gate never passes. `action` must not wait
        for anything this runner's lock guards."""
        def busy(resource: str) -> Optional[str]:
            return self._busy_locked(resource)

        with self._lock:
            return action(busy)

    def busy_reason(self, resource: str = GPU) -> Optional[str]:
        """Why `resource`'s slot is not free now, as a clause, or None: **the
        one check** `run_with_slots` gives its action, read without acting,
        so a page says the reason an Apply or a start would give (T06).

        Raises:
            ValueError: `resource` is not one of the runner's (`RESOURCES`).
        """
        with self._lock:
            return self._busy_locked(resource)

    def _busy_locked(self, resource: str) -> Optional[str]:
        """The slots closed (a stop or a restart), or a job holding
        `resource`'s slot (running or stopping), as a clause; None when the
        slots are open and that one is idle. Called under the lock."""
        if resource not in self._slots:
            raise ValueError(f"{resource!r} is not a resource of the job runner "
                             f"(one of {list(RESOURCES)}).")
        if self._closed_by is not None:
            return "the backend is stopping or restarting"
        held = self._slots[resource]
        if held is not None and held.status in BUSY_STATUSES:
            doing = "is running" if held.status == "running" else "is still stopping"
            return (f"{held.kind.noun.lower()} {doing} in this service's job runner "
                    f"(job {held.job_id})")
        return None

    def running_jobs(self) -> List[Dict[str, Any]]:
        """The jobs holding a slot now (running or stopping), the GPU slot's
        first, each as `active_job` describes one, with its slot's resource
        and its type's noun: what Restart Backend and Stop service are refused
        for, in the running job's words (`backend_control`)."""
        with self._lock:
            return self._running_locked()

    def _running_locked(self) -> List[Dict[str, Any]]:
        return [{**self._describe_locked(job), "resource": resource, "noun": job.kind.noun}
                for resource, job in self._slots.items() if job is not None]

    def _slot_refusal_locked(self, wanted: JobType) -> Optional[str]:
        """Why `wanted` cannot start now, or None. Called under the lock.

        **Closed slots refuse first** (`close`): the backend is stopping, so
        nothing starts, by any route. **Busy means running or stopping, for
        any type of the same slot** (`wanted.resource`), so a start while a
        stop is still waiting for its process is refused, and the process
        that stop is ending can never be replaced under it. A data job and a
        GPU job never refuse each other.

        **A start resolved from one reading of the saved settings is refused
        when an Apply has replaced that reading since**
        (`start_from_one_reading`; `SETTINGS_APPLIED_MEANWHILE`): read here,
        under the lock every Apply writes under (`run_with_slots`), before
        anything else reads a setting, so the job either takes exactly what is
        applied or is resolved again; and once it holds its slot, an Apply of
        what it uses waits (`settings_store.APPLY_GATES`). A start with no
        reading held (an API route's, given its paths) is not asked.

        **Only a GPU start reads the deployment's GPU lock**: a job started
        elsewhere (a CLI over SSH) is refused here, naming its holder, and a
        lock setting that cannot be used refuses every GPU start rather than
        running unlocked; a check of it that the system refuses is said as a
        start the server could not make (`start_failure_words`). **This
        service's CUDA inference** holding it is named as such, with how to stop
        it (I8), by the one rule that names it (`gpu_lock.held_by_inference`).
        Words only: the flock decides, and starting a job never unloads a
        model. A data job never reads or takes
        the GPU lock (C2), so it needs neither CUDA nor a workspaces root of
        the runner's.
        """
        if self._closed_by is not None:
            return self.STOPPING
        held = self._slots[wanted.resource]
        if held is not None and held.status in BUSY_STATUSES:
            doing = "is already running" if held.status == "running" else "is still stopping"
            one = "one GPU job runs" if wanted.resource == GPU else "one data job runs"
            return (f"{held.kind.noun} {doing} (job {held.job_id}); {one} at a time, so "
                    f"{wanted.noun.lower()} cannot start until it has ended. "
                    "Nothing was started.")
        refusal = self._reading_refusal_locked()
        if refusal is not None:
            return refusal
        if wanted.resource != GPU:
            return None
        lock = lock_state()
        if lock.get("refused_by_system") in (OPEN_FILES, OTHER_CAUSE):
            # The system refused the lock's check (with no descriptor free, the first step
            # of a start that fails): a start the server could not make, said by the cause's
            # class as at its process; `lock_state` logged the exception (R2 fix round 2, N1).
            return start_failure_words(wanted, open_files=lock["refused_by_system"] == OPEN_FILES,
                                       lock_check=True)
        if lock["problem"]:
            # A permission refusal of the saved settings file that names the lock is a lock
            # not checked, as every viewer reads it (`server_settings.gpu_lock_lead`; BACKLOG
            # 120, fix round 2, G5), in the location's own words: the file and its step.
            how = "checked" if lock.get("refused_by_system") else "used"
            return f"The GPU lock cannot be {how}: {lock['problem']} Nothing was started."
        if lock["held_by"]:
            if held_by_inference(lock):
                return ("The GPU is in use by this service's inference: a model is loaded on "
                        f"CUDA and holds the GPU lock. To start {wanted.noun.lower()}, "
                        f"{STOP_INFERENCE}. Nothing was started.")
            return (f"The GPU is in use: the GPU lock {lock['path']} is held by "
                    f"{lock['held_by']}. One managed GPU job runs at a time. "
                    "Nothing was started.")
        return None

    def reading_refusal(self) -> Optional[str]:
        """**`SETTINGS_APPLIED_MEANWHILE` when an Apply has replaced the reading
        of the saved settings this thread holds** (`deployment_settings.
        one_reading`), else None (none held, or still in effect): the check a
        job's start makes in `_slot_refusal_locked`, under the lock every Apply
        writes under (`run_with_slots`), for a step that writes and is no job:
        the evaluation import's commit, which holds the results registry's
        Apply off while it writes (`registry_imports.importing`) and asks this once it
        does, so an Apply either came first and the step is resolved again, or
        waits for it (the review of `88bbccd`, JS-1, 2026-12-01)."""
        with self._lock:
            return self._reading_refusal_locked()

    @staticmethod
    def _reading_refusal_locked() -> Optional[str]:
        """`reading_refusal`'s answer. Called under the lock."""
        reading = deployment_settings.held_reading()
        if reading is not None and not reading.in_effect():
            return SETTINGS_APPLIED_MEANWHILE
        return None

    def serving_refusal(self) -> Optional[str]:
        """Why this service's CUDA inference cannot load now, or None: read
        under the runner's lock **by a load that already holds the GPU lock**
        (`src/api/main.py`, the serving lifecycle).

        The runner checks the lock and spawns its job in one section under
        its lock (`start_training`, `start_test`, the next finetune child),
        and the job's process takes the lock only later, in its own `main`.
        Read after the lock is held, this closes that window: either the
        runner's check came first, and its job holds the slot here, or it
        comes after and finds the lock held. A closed slot refuses too: the
        backend is stopping or restarting. **Only the GPU slot counts**: a
        data job never uses the GPU. CPU serving never asks.
        """
        with self._lock:
            if self._closed_by is not None:
                return ("CUDA inference is refused: the backend is stopping or restarting, so "
                        "nothing new runs on the GPU.")
            active = self._slots[GPU]
            if active is not None and active.status in BUSY_STATUSES:
                doing = "is running" if active.status == "running" else "is still stopping"
                return (f"CUDA inference is refused: the GPU is in use, since "
                        f"{active.kind.noun.lower()} {doing} in this service's job runner (job "
                        f"{active.job_id}). Load again once it has ended.")
        return None

    def _spawn_locked(self, kind: JobType, argv: List[str], *,
                      inputs: Dict[str, Any], cleanup: Sequence[Path] = (),
                      run_dir: Optional[Path] = None,
                      config: dict[str, Any] | None = None,
                      reports_dir: Optional[Path] = None,
                      reports_before: Optional[Set[str]] = None,
                      outcome_path: Optional[Path] = None,
                      sigint_held: bool = False,
                      job_id: Optional[str] = None,
                      owned_paths: Sequence[Path] = (),
                      progress_path: Optional[Path] = None,
                      record_path: Optional[Path] = None,
                      child: _Child | None = None) -> Tuple[Optional[_Job], str]:
        """Launch `argv` as a job of `kind` in its slot and start its monitor.
        Called under the lock, after `_slot_refusal_locked` found the slot
        free.

        The child inherits the backend's environment: the CUDA allocator
        (tests/unit/test_train_allocator.py) and the GPU lock's settings, so
        it takes the lock the runner checked. A child with a progress file (a
        data job's) is also told this process's pid (`OWNER_ENV`): the parent
        it must have, so one adopted before it built its `JobProgress` still
        publishes nothing (`JobProgress.check_parent`). With `sigint_held` (a
        test run, a data job) the process starts with SIGINT blocked until its
        program takes it (`_started_with_sigint_held`). A data job
        (`start_data_job`) passes its own id, the paths it owns, its progress
        file and its record, which is written **before** the process is
        started (status ``starting``) and again with its pid after: a service
        that dies in between leaves a record its next start reads as
        interrupted. A record that cannot be written refuses the start,
        nothing started. A training job keeps its own `run_dir` and request
        (`config`), which its status reads; a job whose process could not
        start keeps its request and no run directory (BACKLOG 117). A Fine-tune
        child's job (`child`) is that child's whether it started or not, so its
        status shows its own Fine-tune start (fix round 2, N1). Such a job, its
        record and the answer say `start_failure_words`; the exception's text is
        written to the service log only (Codex's review of `768e217f`, S7-R2).
        """
        job_id = job_id or _new_job_id(kind.name)
        started = datetime.now()
        record = None
        if record_path is not None:
            record = {"format": RECORD_FORMAT, "job_id": job_id, "kind": kind.name,
                      "resource": kind.resource, "status": "starting",
                      "owner_pid": os.getpid(), "owner_identity": _process_identity(os.getpid()),
                      "pid": None, "started": _utc(started), "ended": None, "exit_code": None,
                      "error_message": None, "inputs": inputs,
                      "owned_paths": [str(path) for path in owned_paths]}
            try:
                _write_record(record_path, record)
            except OSError as exc:
                # The system refused the record's write: its class and next step, the
                # record's file and the exception in the service log (N3, BACKLOG 122).
                said, step = refusal_logged(exc, system_refusals.WRITE,
                                            f"{kind.noun} could not be recorded in {record_path}")
                return None, (f"{kind.noun} could not be recorded ({said}), so a restart could "
                              f"not recover it. {step} Nothing was started.")
            except (TypeError, ValueError) as exc:
                error = (f"{kind.noun} could not be recorded ({exc}), so a restart could not "
                         "recover it. Nothing was started.")
                logger.error(error)
                return None, error
        logger.info("Starting %s job %s: %s", kind.name, job_id, " ".join(argv))
        # No `env=` but for a child that reports progress: the backend's own
        # environment, with the runner named in it.
        named = ({"env": {**os.environ, OWNER_ENV: str(os.getpid())}}
                 if progress_path is not None else {})
        try:
            with _started_with_sigint_held() if sigint_held else contextlib.nullcontext():
                process = subprocess.Popen(
                    argv,
                    cwd=str(PROJECT_ROOT),
                    **named,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    # Output that is not valid in the locale's encoding must not stop
                    # the reader: a reader that stops lets the pipe fill and blocks
                    # the job.
                    errors="replace",
                    # **Each job leads its own process group** (P2-3): on POSIX the
                    # child calls setpgid(0, 0) before it runs the script, so every
                    # process it forks (one forked without exec shares the GPU
                    # lock's open file) is in the group a stop and the monitor end,
                    # never the backend's; so `JOB_DETACHED_SIGNALS` no longer
                    # reach it, and its host routes them. On Windows
                    # CREATE_NEW_PROCESS_GROUP, which CTRL_BREAK_EVENT is sent to.
                    **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                       if sys.platform == "win32" else {"process_group": 0}),
                )
        except (OSError, ValueError) as e:
            # The cause's class in our words for the answer, the job, its record and every
            # page; the exception's text in the service log only (S7-R2, §9b).
            error = start_failure_words(kind, e)
            ended = datetime.now()
            # Its own request, and no run directory: its process never claimed one.
            self._last[kind.name] = _Job(kind, job_id, started, status="failed",
                                         error_message=error, inputs=inputs, ended=ended,
                                         owned_paths=list(owned_paths), record_path=record_path,
                                         config=config, child=child)
            for path in cleanup:
                _remove(path)
            # The job existed, and ended other than completed: what it owned
            # goes (§2.7), and its record says how it ended.
            _remove_owned(owned_paths, job_id, inputs)
            if record is not None:
                self._close_record(record_path, {**record, "status": "failed",
                                                 "ended": _utc(ended), "error_message": error})
            logger.error("The %s process of job %s could not be started: %s", kind.name, job_id,
                         e, exc_info=True)
            return None, error

        job = _Job(kind, job_id, started, process=process, inputs=inputs,
                   cleanup=list(cleanup), run_dir=run_dir, config=config,
                   reports_dir=reports_dir,
                   reports_before=set(reports_before or ()), outcome_path=outcome_path,
                   group=_job_group(process), owned_paths=list(owned_paths),
                   progress_path=progress_path, record_path=record_path, child=child)
        self._last[kind.name] = job
        self._slots[kind.resource] = job
        if record is not None:
            # Its pid, once it has one; a record left "starting" by a failed
            # write here still reads as interrupted after a restart.
            self._close_record(record_path, {**record, "status": "running",
                                             "pid": getattr(process, "pid", None)})
        threading.Thread(target=self._monitor, args=(job,), daemon=True,
                         name=f"{kind.name}-monitor").start()
        return job, ""

    @staticmethod
    def _close_record(path: Path, record: Mapping[str, Any]) -> None:
        """A record written again as it now reads; a failure is logged (the
        record then says less than the job did, and a restart reads it as
        interrupted at worst)."""
        try:
            _write_record(path, record)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("The record of job %s could not be written (%s).",
                           record.get("job_id"), exc)

    def active_job(self) -> Optional[Dict[str, Any]]:
        """The job holding the GPU slot (running or stopping), or None."""
        with self._lock:
            return self._describe_active_locked()

    def _describe_active_locked(self) -> Optional[Dict[str, Any]]:
        job = self._slots[GPU]
        return None if job is None else self._describe_locked(job)

    @staticmethod
    def _describe_locked(job: _Job) -> Dict[str, Any]:
        return {"job_type": job.kind.name, "job_id": job.job_id, "status": job.status,
                "pid": job.process.pid if job.process else None,
                "start_time": job.started.isoformat()}

    def writing_run_dirs(self) -> Tuple[Path, ...]:
        """**The run directories a training of this service writes now**: the
        resolved `run_dir` of the job holding the GPU slot while it is a
        training (a base run, a continuation, or a Fine-tune child, each of
        which is a training job with its own run directory) that is running
        or stopping; empty otherwise. A package export refuses a run among
        them (`docs/working/packages/SPEC.md` B.3): its ``last.pt`` and best-k
        files are replaced every epoch. A training started by hand is not
        known here; the export binds each copy to the digest its one read
        took, so such a run is refused as changed while it was copied."""
        with self._lock:
            job = self._slots[GPU]
            if (job is None or job.kind.name != "training" or job.status not in BUSY_STATUSES
                    or job.run_dir is None):
                return ()
            run_dir = job.run_dir
        resolved = _resolved(run_dir)
        return (resolved,) if resolved is not None else ()

    def gpu_state(self) -> Dict[str, Any]:
        """The GPU slot as both GPU job types' statuses show it: the job
        holding it, if any, and the deployment's GPU lock at this instant. A
        data job never shows here."""
        active = self.active_job()
        return {"busy": active is not None, "job": active, "lock": lock_state()}

    # =========================================================================
    # Training Control
    # =========================================================================

    def start_training(
        self,
        config: Dict[str, Any],
        *,
        expected_dataset_fingerprint: Optional[str] = None,
        expected_parent_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Start a training run as a subprocess.

        Args:
            config: Training configuration dict (mirrors TrainConfig fields).
            expected_dataset_fingerprint: the full dataset fingerprint (the
                SHA-256 of the workspace's ``split_manifest.json``) the caller
                showed when the run was asked for (M5-2: the Training run bar
                sends the one it displayed; the API takes it as an optional
                field). The manifest is read again first, and a different one is
                refused (`dataset_refusal`) before anything is written or
                started. **The training process checks it again on its own one
                manifest read** (`--expect-dataset-sha256`, review of 8242b47,
                P2-2), so a manifest replaced after this check is refused
                there, before the graph and samples are read and before
                anything is written, never trained on.
            expected_parent_sha256: for a run continued (`resume_from`) or
                branched (`branch_from`) from a parent, the SHA-256 of the
                parent the caller showed (the Continue drawer's model
                fingerprint; the API takes it as an optional query parameter).
                Compared by this start's own preview of the parent
                (`preview_continuation` or `preview_branch`, through their one
                read, the one place a caller's digest is compared); a different
                file is refused before anything is written or started
                (``parent_changed: True``, for a caller to add what to do).
                **Whether or not it is given, the training process is bound to
                the parent this start decided on** (`--expect-resume-sha256`,
                or `--expect-parent-sha256` for a branch, with the digest of
                that preview's read, root-cause round P22-S1; decision B2): the
                run's placement under the parent's architecture, its stage and
                task, and the extend mode come from that read, and a file
                replaced after it is refused by the process before it is
                loaded. The process then checks the parent against the
                workspace's data and split and plans again on those bytes.

        **A new run** (no `resume_from`, no `branch_from`) is a model bundle
        base: its configuration is checked whole first (`_new_bundle_run`: its
        stage ``base``, only the settings a base reads and the run keys, each
        value its field spec takes and the rules across settings holding; a
        request without a stage, and a finetune, which starts through
        `start_finetune`, are refused here as invalid settings, nothing
        spawned or written), and it is filed under its model spec's encoder
        kind. A continued run takes its parent's stage and task from the
        preview's read of the parent's record; a continued run's request that
        states a learning stage (the API's start may state one) is refused by
        the preview unless the parent's record holds that stage, as any
        explicit setting other than the parent's is. **A branch** (contract
        §9.2; decisions B1, B2) goes through the same slot, run directory,
        configuration file and spawn: `preview_branch` decides it (a refusal
        of its settings is ``invalid_settings``), and it is filed under its
        parent's architecture with its parent's stage and task. A request
        naming two parents is refused first (`run_plan.parents_problem`).
        **The device is resolved before any parent is read or anything is
        spawned** (`training_device.resolve_training_device`, the rule the
        training process resolves its device by; decision S4), so a device
        this host cannot give is refused here in the process's sentence, and
        the previews judge the run on the device it would have.

        Returns:
            Status dict with success/error info. Refused while any GPU job is
            running or stopping, or while the GPU lock is held elsewhere.
        """
        from src.utils.run_plan import parents_problem

        refusal = workspace_problem(config.get("data_dir")) or parents_problem(config)
        if refusal:
            return {"success": False, "invalid_settings": True,
                    "error": f"{refusal} Nothing was started.",
                    "status": self.get_job_status_word("training")}
        bundle_encoder = None
        if not (config.get("resume_from") or config.get("branch_from")):
            bundle_encoder, refusal = _new_bundle_run(config)
            if refusal:
                return {"success": False, "invalid_settings": True,
                        "error": f"{refusal} Nothing was started.",
                        "status": self.get_job_status_word("training")}
        device, refusal = _training_device(config.get("device", "auto"))
        if refusal:
            return {"success": False, "error": refusal,
                    "status": self.get_job_status_word("training")}

        # The dataset the caller showed, checked first: nothing is read from a
        # parent, named, written or started for a dataset that changed since.
        if expected_dataset_fingerprint is not None:
            refusal = self.dataset_refusal(config.get("data_dir", ""),
                                           expected_dataset_fingerprint)
            if refusal:
                return {"success": False, "error": refusal, "dataset_changed": True,
                        "status": self.get_job_status_word("training")}

        # A run continued from a parent is decided by the parent's record
        # (contract M3a-3): refused here as the training process would refuse
        # it, and placed under the parent's architecture, which it inherits.
        # The process decides again on the same bytes: it is given the digest
        # of this read and refuses any other (P22-S1). Read before the lock, so
        # the status stays readable meanwhile.
        architecture = bundle_encoder
        parent_sha256 = parent_flag = None
        if expected_parent_sha256 is not None and not (config.get("resume_from")
                                                       or config.get("branch_from")):
            return {"success": False, "status": self.get_job_status_word("training"),
                    "error": "A parent's model fingerprint was sent, but this request "
                             "continues no checkpoint (resume_from) and branches none "
                             "(branch_from). Nothing was started."}
        if config.get("branch_from"):
            # A branch, decided by its one preview as the training process
            # decides it, and bound to that read (decision B2).
            preview = self.preview_branch(
                config["branch_from"], device=device,
                requested={k: v for k, v in config.items() if k != "branch_from"},
                expected_sha256=expected_parent_sha256)
            if not preview["ok"]:
                return {"success": False, "error": preview["reason"],
                        "parent_changed": preview.get("changed", False),
                        **({"invalid_settings": True} if preview.get("invalid_settings")
                           else {}),
                        "status": self.get_job_status_word("training")}
            parent_sha256, parent_flag = preview["sha256"], "--expect-parent-sha256"
            architecture = preview["architecture"]
            config = {**config, "learning_stage": preview["learning_stage"],
                      **({"task": preview["task"]} if preview.get("task") else {})}
        if config.get("resume_from"):
            preview = self.preview_continuation(
                config["resume_from"], device=device,
                extend_epochs=config.get("extend_epochs"),
                requested={k: v for k, v in config.items() if k != "resume_from"},
                expected_sha256=expected_parent_sha256)
            if not preview["ok"]:
                return {"success": False, "error": preview["reason"],
                        "parent_changed": preview.get("changed", False),
                        **({"invalid_settings": True} if preview.get("invalid_settings")
                           else {}),
                        "status": self.get_job_status_word("training")}
            parent_sha256, parent_flag = preview["sha256"], "--expect-resume-sha256"
            architecture = preview.get("architecture") or architecture
            if preview.get("learning_stage"):
                # A model bundle parent: the process runs the bundle path only
                # when told its stage (and task), read from this preview's read
                # of the parent's record; it decides again on the same bytes.
                config = {**config, "learning_stage": preview["learning_stage"],
                          **({"task": preview["task"]} if preview.get("task") else {})}

        kind = JOB_TYPES["training"]
        with self._lock:
            refusal = self._slot_refusal_locked(kind)
            if refusal:
                return {"success": False, "error": refusal,
                        "status": self._status_locked("training")}

            # **The run's own directory** (contract M3a-2): named here, so the
            # status and the console know where its logs and checkpoints will be,
            # and handed to the training process, which claims it after its
            # inputs pass. An explicit one must be free; nothing is created here.
            from src.utils.checkpoint_paths import (
                check_run_dir_free, propose_run_dir, refuse_retired_locations,
            )

            try:
                refuse_retired_locations(config, source="This training request")
                workspace = self.workspace_path(config.get("data_dir", ""))
                if config.get("run_dir"):
                    run_dir = check_run_dir_free(config["run_dir"], data_dir=workspace)
                else:
                    run_dir = propose_run_dir(workspace, architecture, config.get("run_name"))
            except (ValueError, OSError) as e:
                return {"success": False, "error": str(e),
                        "status": self._status_locked("training")}

            config = {**config, "run_dir": str(run_dir)}
            self._config = config
            self.run_dir = run_dir
            self._finetune = None

            # Write config to temp YAML
            temp_fd, temp_path = tempfile.mkstemp(suffix=".yaml", prefix="train_config_")
            config_path = Path(temp_path)
            try:
                with os.fdopen(temp_fd, "w") as f:
                    yaml.dump(config, f, default_flow_style=False)
            except Exception:
                config_path.unlink(missing_ok=True)
                raise

            cmd = [sys.executable, str(PROJECT_ROOT / kind.script), "--config", str(config_path)]
            # The process's own checks on its one read of the parent (P22-S1)
            # and of the manifest (P2-2): arguments, not configuration keys,
            # since they are preconditions of this job and not settings the run
            # records.
            if parent_sha256 is not None:
                cmd += [parent_flag, parent_sha256]
            if expected_dataset_fingerprint is not None:
                cmd += ["--expect-dataset-sha256", expected_dataset_fingerprint]
            job, error = self._spawn_locked(kind, cmd, inputs={"config_path": str(config_path)},
                                            cleanup=[config_path], run_dir=run_dir,
                                            config=config)
            if job is None:
                return {"success": False, "error": error, "status": "failed"}

            logger.info(f"Training started (PID: {job.process.pid}), run directory {run_dir}")
            return {
                "success": True,
                "job_id": job.job_id,
                "pid": job.process.pid,
                "status": "running",
                "config_path": str(config_path),
                "run_dir": str(run_dir),
            }

    def dataset_refusal(self, data_dir: str, expected: Any) -> Optional[str]:
        """Why a run on `data_dir` must not start for a caller that showed the
        dataset fingerprint `expected`, or None: the workspace's
        ``split_manifest.json`` is read again through its one reader, which
        compares `expected` before decoding (`read_split_manifest(
        expected_sha256=)`, P22-S2) and raises `DatasetChanged`, the refusal
        the training process says too. A value that is not a full SHA-256
        hexdigest is refused, and so is a manifest that cannot be read now:
        nothing then says the run would use what was shown. A read the system
        refused says its class and next step (N3, BACKLOG 122: it said
        "(OSError)"); a manifest that is not one, the reader's refusal's type."""
        if not (isinstance(expected, str) and _SHA256.fullmatch(expected)):
            return ("The dataset fingerprint sent with the start is not a full SHA-256 "
                    "hexdigest, so the dataset cannot be checked. Nothing was started.")
        from src.kg.artifacts import MANIFEST_FILENAME, DatasetChanged, read_split_manifest

        workspace: Path | None = None
        try:
            workspace = self.workspace_path(data_dir)
            read_split_manifest(workspace, expected_sha256=expected)
        except DatasetChanged as exc:
            return f"{exc} Nothing was started."
        except OSError as exc:
            return f"{_manifest_unreadable(workspace, exc)} Nothing was started."
        except ValueError as exc:  # the reader's refusals name the path
            return (f"The dataset's {MANIFEST_FILENAME} cannot be read now "
                    f"({type(exc).__name__}). Nothing was started.")
        return None

    def start_finetune(self, inputs: FinetuneInputs, *,
                       expected_dataset_fingerprint: Optional[str] = None) -> Dict[str, Any]:
        """**One to three finetune children from one base, in order** (README
        §1, "Children never chain"; contract §9.3 hazard 6): one training job
        per task, each its own run with its own record, status, failure and
        cancellation; the parent is only read.

        Refused before anything starts: no task, more than three, one twice or
        one this build does not train; a setting not every chosen task reads,
        a value its field spec refuses or a setting a child would not read
        (`run_plan.new_run_problem`, the check a base start and each child's
        process share), a model spec for more than one task; a device this
        host cannot give (`training_device.resolve_training_device`, as each
        child's process resolves it); a dataset that
        changed; a parent that is
        not a base with weights, or not the bytes the caller showed, or was
        trained on another graph than the workspace's; **what a child's
        process checks against its base** (`_finetune_base_problem`: a model
        spec of another graph side, a hop list that does not fit its encoder,
        another split seed); for a gene or
        patients-like-me task, a functional fixture that is absent or derived
        from another build of the workspace (`read_fixture_record`); a busy
        slot. **The graph and the fixture are checked as each child's process
        checks them** (`read_finetune_parent`, `with_task_data`), in its order,
        the parent's stage first (README §8, regression 7), so a start every
        child would refuse starts none (decision 3). Then the first child
        starts; each next one starts when the one before has ended, whatever
        its ending, unless a stop cancelled the rest; a first child that
        cannot start ends the start, its job's status showing this start with
        the rest cancelled. **Between children the
        slot's rules decide** (`_slot_refusal_locked`): when the GPU lock is
        held elsewhere, or the backend is stopping, the remaining children are
        refused and say why; nothing waits. Every child is bound to the
        digest of this start's read of the parent (`--expect-parent-sha256`).
        """
        from src.kg.artifacts import (
            MANIFEST_FILENAME, DatasetChanged, manifest_section, read_split_manifest,
        )
        from src.kg.task_fixture import FIXTURE_TASKS, TaskFixtureError, read_fixture_record
        from src.models.bundle.record import (
            ModelRecordError, finetune_parent_problem, read_model_record,
        )
        from src.models.bundle.spec import TASKS
        from src.utils.checkpoint_io import CheckpointChanged, read_checkpoint
        from src.utils.checkpoint_paths import refusal_line
        from src.utils.run_plan import new_run_problem

        def refused(why: str) -> Dict[str, Any]:
            return {"success": False, "error": f"{why} Nothing was started.",
                    "status": self.get_job_status_word("training")}

        if workspace_problem(inputs.data_dir):
            # A request that names no workspace is invalid, as a base start's
            # is (422; Codex's review of 4b0e5b83, answer 4, 2026-12-15:
            # until then this one answered 409, kept for a job-state conflict).
            return {**refused(NO_WORKSPACE), "invalid_settings": True}
        tasks = tuple(inputs.tasks)
        if not 1 <= len(tasks) <= 3:
            return refused("A Fine-tune start names one to three tasks.")
        unknown = [task for task in tasks if task not in TASKS]
        if unknown:
            return refused(f"{unknown[0]!r} is not a task; one of {list(TASKS)}.")
        if len(set(tasks)) != len(tasks):
            return refused("A task is named more than once; each task is one child.")
        problem = new_run_problem("finetune", tasks, inputs.settings)
        # A spec is one task's (its patient encoder and task head); a null one
        # is no spec: each child then builds its base's graph side with its
        # own task's reference head, as its process does.
        if (problem is None and inputs.settings.get("model_spec") is not None
                and len(tasks) > 1):
            problem = (f"model_spec is one task's spec (its patient encoder and task head), and "
                       f"a Fine-tune start of {_task_words(tasks)} would give it to every child; "
                       "start each task with its own.")
        if problem:
            return {**refused(problem), "invalid_settings": True}
        # Every child's device, as each child's process resolves it, before
        # anything of the workspace or the base is read (decision S4).
        _device, refusal = _training_device(inputs.device)
        if refusal:
            return {"success": False, "error": refusal,
                    "status": self.get_job_status_word("training")}
        if expected_dataset_fingerprint is not None:
            refusal = self.dataset_refusal(inputs.data_dir, expected_dataset_fingerprint)
            if refusal:
                return {"success": False, "error": refusal, "dataset_changed": True,
                        "status": self.get_job_status_word("training")}
        # The workspace every child trains on: its graph and the build its
        # fixture must be derived from (against the fingerprint shown, if any).
        workspace = self.workspace_path(inputs.data_dir)
        try:
            manifest = read_split_manifest(workspace, expected_sha256=expected_dataset_fingerprint)
            graph = manifest_section(manifest.manifest, manifest.identity.path,
                                     "artifacts").get("kg")
        except DatasetChanged as exc:
            return {**refused(str(exc)), "dataset_changed": True}
        except OSError as exc:  # a read the system refused: its class (N3, BACKLOG 122)
            return refused(_manifest_unreadable(workspace, exc))
        except ValueError as exc:  # the reader's refusals name the path
            return refused(f"The dataset's {MANIFEST_FILENAME} cannot be read now ({exc}).")

        # The parent, read once, against the digest shown (the training
        # process reads it again against this read's digest).
        path = Path(inputs.finetune_from)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        try:
            read = read_checkpoint(path, map_location="cpu", weights_only=True,
                                   expected_sha256=inputs.expected_parent_sha256)
            record = read_model_record(read.checkpoint)
        except CheckpointChanged as exc:
            now = f"it holds {exc.found[:12]} now" if exc.found is not None else "it is gone"
            return {**refused(f"The parent {path.name} changed since it was chosen: {now}."),
                    "parent_changed": True}
        except FileNotFoundError:
            # Said from its name: the system's text names the server's path.
            return refused(f"The parent {path.name} is gone.")
        except ModelRecordError as exc:
            return refused(f"The parent {path.name}: {exc}.")
        except Exception as exc:  # noqa: BLE001 - a refusal to show
            # Its kind as the reference, the loader's text in the service log (LR-S 三).
            logger.warning("The parent %s could not be read", path, exc_info=True)
            return refused(f"The parent {path.name}: {refusal_line(exc)}.")
        problem = finetune_parent_problem(record, read.checkpoint)
        if problem:
            return refused(f"The parent {path.name} {problem}")
        trained_on = record.data_roles.get("kg")
        if trained_on != graph:
            return refused(f"The parent {path.name} was trained on another knowledge graph "
                           f"({str(trained_on)[:12]}; this workspace's is {str(graph)[:12]}); "
                           "its learned node table belongs to that graph.")
        on_fixture = [task for task in tasks if task in FIXTURE_TASKS]
        if on_fixture:
            try:
                read_fixture_record(workspace, manifest_sha256=manifest.identity.sha256)
            except TaskFixtureError as exc:
                verb = "trains" if len(on_fixture) == 1 else "train"
                return refused(f"{_task_words(on_fixture)} {verb} on the gene task's functional "
                               f"fixture: {exc}.")
        # What each child's process checks against its base once it has read
        # its data, in its order (`train_model.train`).
        problem = _finetune_base_problem(inputs.settings, tasks, record)
        if problem:
            return {**refused(problem), "invalid_settings": True}

        sequence = _Finetune(inputs=FinetuneInputs(**{**inputs.__dict__, "finetune_from": str(path),
                                                      "tasks": tasks}),
                             parent_sha256=read.identity.sha256,
                             encoder=record.model_spec.encoder.kind,
                             children=[_Child(task) for task in tasks],
                             expected_dataset_fingerprint=expected_dataset_fingerprint)
        kind = JOB_TYPES["training"]
        with self._lock:
            refusal = self._slot_refusal_locked(kind)
            if refusal:
                return {"success": False, "error": refusal,
                        "status": self._status_locked("training")}
            first = sequence.children[0]
            error = self._launch_child_locked(sequence, first)
            latest = self._last.get("training")
            if latest is not None and latest.child is first:
                # The job the status shows is this start's first child, running
                # or failed to start: the status shows this start, never the
                # one before (fix round 2, N1). A child that failed before its
                # job existed leaves the job and the start shown as they were.
                self._finetune = sequence
            if error is not None:
                sequence.end_queued("cancelled", "Cancelled: the first child could not start.")
                return {"success": False, "error": error, "status": "failed"}
            return {"success": True, "finetune": sequence.describe(), "status": "running"}

    def _launch_child_locked(self, sequence: _Finetune, child: _Child) -> Optional[str]:
        """Start `child` as a training job: its own run directory under the
        parent's encoder kind, a configuration of only what was asked (the
        task's recipe fills the rest), bound to the parent's digest. Called
        under the lock, the slot free. Returns why it could not start, after
        recording it on the child, or None."""
        from src.utils.checkpoint_paths import propose_run_dir

        inputs = sequence.inputs
        kind = JOB_TYPES["training"]

        def refused_by_the_system(exc: OSError, what: str) -> str:
            # Before its process, as when its process could not be started: the
            # cause's class in our words, the exception's text in the service log only
            # (S7-R2; fix round 1, F1: it said "Its configuration could not be written
            # ([Errno 24] Too many open files: '/tmp/…')" and logged nothing).
            logger.error("The Fine-tune child %s could not be started: %s: %s", child.task,
                         what, exc, exc_info=True)
            child.status, child.error = "failed", start_failure_words(kind, exc)
            return child.error

        try:
            run_dir = propose_run_dir(self.workspace_path(inputs.data_dir), sequence.encoder,
                                      "-".join(filter(None, (inputs.run_name, child.task))))
        except ValueError as exc:  # a refusal in our words, as a base start says it
            child.status, child.error = "failed", str(exc)
            return str(exc)
        except OSError as exc:
            return refused_by_the_system(exc, "its run directory could not be named")
        config = {"data_dir": inputs.data_dir, "learning_stage": "finetune", "task": child.task,
                  "finetune_from": inputs.finetune_from, "device": inputs.device,
                  **dict(inputs.settings), "run_dir": str(run_dir)}
        try:
            temp_fd, temp_path = tempfile.mkstemp(suffix=".yaml", prefix="train_config_")
        except OSError as exc:
            return refused_by_the_system(exc, "its configuration file could not be opened")
        config_path = Path(temp_path)
        try:
            with os.fdopen(temp_fd, "w") as f:
                yaml.dump(config, f, default_flow_style=False)
        except OSError as exc:
            # The same file's refusal says what its opening's does (R2 fix round 2, N2: it
            # said "Its configuration could not be written (an unexpected error, written to
            # the service log).", with no next step).
            config_path.unlink(missing_ok=True)
            return refused_by_the_system(exc, "its configuration file could not be written")
        except Exception:  # noqa: BLE001 - a fault of the write: any other cause's words (§9b)
            logger.exception("The Fine-tune child %s could not be started: its configuration "
                             "file could not be written", child.task)
            config_path.unlink(missing_ok=True)
            child.status, child.error = "failed", start_failure_words(kind)
            return child.error
        cmd = [sys.executable, str(PROJECT_ROOT / kind.script), "--config", str(config_path),
               "--expect-parent-sha256", sequence.parent_sha256]
        if sequence.expected_dataset_fingerprint is not None:
            cmd += ["--expect-dataset-sha256", sequence.expected_dataset_fingerprint]
        job, error = self._spawn_locked(kind, cmd, inputs={"config_path": str(config_path),
                                                           "finetune_task": child.task},
                                        cleanup=[config_path], run_dir=run_dir, config=config,
                                        child=child)
        if job is None:
            child.status, child.error = "failed", error
            return error
        child.status, child.job_id, child.run_dir = "running", job.job_id, str(run_dir)
        self._config = config
        self.run_dir = run_dir
        logger.info("Finetune child %s started (job %s), run directory %s", child.task,
                    job.job_id, run_dir)
        return None

    def _child_ended_locked(self, job: _Job) -> None:
        """A finetune child's job has ended (its status recorded): start the
        next queued child unless a stop cancelled them, the slot's rules
        permitting, or refuse the rest with why. Called under the lock, from
        the monitor, once the slot is free."""
        child, sequence = job.child, self._finetune
        child.status, child.error = job.status, job.error_message
        if sequence is None or child not in sequence.children:
            return
        if job.status == JOB_TYPES["training"].stopped_status or sequence.cancelled:
            sequence.cancelled = True
            sequence.end_queued("cancelled", "Cancelled: the training was stopped.")
            return
        queued = sequence.queued()
        if not queued:
            return
        refusal = self._slot_refusal_locked(JOB_TYPES["training"])
        if refusal:
            sequence.end_queued("refused", refusal)
            return
        while queued and self._launch_child_locked(sequence, queued[0]) is not None:
            queued = sequence.queued()

    def stop_training(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Stop the running training subprocess gracefully; a test run is never
        stopped by it. With `job_id`, the one a page showed, only that job:
        a training started since is never stopped by a late request (`_stop`).

        Returns:
            Status dict with result info.
        """
        result, job = self._stop("training", job_id)
        if not result.get("success"):
            return result
        # **Stopped, not completed** (contract M3a): the stage did not finish.
        # What can be continued is the run's last saved snapshot, if any;
        # progress after it is lost. Read from the stopped job's own run
        # directory, whatever was started since the stop ended. A Fine-tune
        # start's cancelled children are named.
        extra = {k: result[k] for k in ("cancelled_children", "message") if k in result}
        return {"success": True, "status": result["status"],
                "outcome": self.latest_snapshot(job.run_dir), **extra}

    # =========================================================================
    # Test runs
    # =========================================================================

    def start_test(self, inputs: TestRunInputs) -> Dict[str, Any]:
        """Start a test run: scripts/measure_scorer.py on one registered cohort
        version (M5), the real CLI, so it stays the single producer.

        `inputs` come from the server's lists and settings; the caller gates
        the call with D8 first. Whoever the caller is, the protocol asked is
        judged on the listed record and version (`reports_dir()`), and the
        deployment's device by the rule every start resolves its device by
        (`measurement_device_refusal`), before the slot is taken, a directory made
        or anything spawned: a refusal answers its reason and "Nothing was
        started.". The run checks the model and
        the cohort itself when it starts, against the digests chosen, never
        trusting a preview. It is given a job directory of its own (removed
        once the run has ended and been read), where it writes its outcome
        (`--outcome`). The version's report store is listed before launch
        too, so a report directory this run created without writing its
        outcome can still be told apart when it ends.
        """
        kind = JOB_TYPES["test"]
        refusal = _code_not_loaded(_TEST_START_MODULES, "a test run")
        if refusal:
            return {"success": False, "error": f"{refusal} Nothing was started.",
                    "status": self.get_job_status_word("test")}
        try:
            reports_dir = inputs.reports_dir()
            device = deployment_device()
        except DeploymentDeviceNotTaken as exc:
            return {"success": False, "error": exc.words(" Nothing was started."),
                    "status": self.get_job_status_word("test")}
        except ValueError as exc:
            return {"success": False, "error": f"{exc} Nothing was started.",
                    "status": self.get_job_status_word("test")}
        refusal = measurement_device_refusal(device, " Nothing was started.")
        if refusal:
            return {"success": False, "error": refusal,
                    "status": self.get_job_status_word("test")}

        with self._lock:
            refusal = self._slot_refusal_locked(kind)
            if refusal:
                return {"success": False, "error": refusal, "status": self._status_locked("test")}
            try:
                before = _report_names(reports_dir)
            except OSError as exc:
                said, step = refusal_logged(exc, system_refusals.LIST,
                                            f"The report store {reports_dir} cannot be listed")
                return {"success": False, "status": self._status_locked("test"),
                        "error": f"The report store {reports_dir} cannot be listed ({said}), so "
                                 "this run's report could not be told from others when it "
                                 f"ends. {step} Nothing was started."}
            try:
                job_dir = Path(tempfile.mkdtemp(prefix="shepherd-test-job-"))
            except OSError as exc:
                said, step = refusal_logged(exc, system_refusals.CREATE,
                                            "A directory for a test run's outcome could not be "
                                            "made")
                return {"success": False, "status": self._status_locked("test"),
                        "error": f"A directory for this run's outcome could not be made "
                                 f"({said}). {step} Nothing was started."}
            outcome = job_dir / OUTCOME_FILE
            job, error = self._spawn_locked(
                kind, build_test_argv(inputs, device, outcome),
                inputs={**inputs.summary(), "device": device or "auto"},
                cleanup=[job_dir], reports_dir=reports_dir, reports_before=before,
                outcome_path=outcome, sigint_held=True)
            if job is None:
                return {"success": False, "error": error, "status": "failed"}
            return {"success": True, "job_id": job.job_id, "pid": job.process.pid,
                    "status": "running"}

    def cancel_test(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        """Cancel the running test run; training is never stopped by it. With
        `job_id`, the run a page showed, only that run: a cancel that arrives
        after it ended never reaches a run started since (`_stop`).

        Returns, once the process has ended, the run's status (`cancelled`, or
        how the run ended on its own when the cancel arrived as it was ending)
        and what it left (`outcome`, read from the disk), both from the run this
        cancel reached, whatever was started since. A run that had already
        ended before the cancel is refused, with how it ended and its outcome.
        """
        result, job = self._stop("test", job_id)
        if job is None:
            return result
        with self._lock:
            outcome = dict(job.outcome) if job.outcome else None
        return {**result, "outcome": outcome}

    # =========================================================================
    # Data jobs (INTERFACE_SPEC §2.7)
    # =========================================================================

    def new_job_id(self, kind: str) -> str:
        """A new id for a job of type `kind`:
        ``<kind>-<YYYYmmdd>-<HHMMSS>-<6 hex>`` (UTC), the form every job of
        this runner has. A data job's service takes it before the job starts,
        to name the job's own staging (``.incoming/<job_id>/``,
        ``.build-<job_id>``) and its plan, and passes it to `start_data_job`.

        Raises:
            ValueError: `kind` is not a job type.
        """
        if kind not in JOB_TYPES:
            raise ValueError(f"{kind!r} is not a job type of this runner "
                             f"(one of {sorted(JOB_TYPES)}).")
        return _new_job_id(kind)

    def start_data_job(self, kind: str, *, job_id: str, args: Sequence[str],
                       inputs: Mapping[str, Any],
                       owned_paths: Sequence[Path],
                       folders: Mapping[str, Path],
                       workspace: Path | None = None,
                       writes: Sequence[tuple[str, Path, str]] = ()) -> Dict[str, Any]:
        """**Start a data job** (a source download batch, a workspace build):
        the script its `JOB_TYPES` row names, with `args`, and the runner's own
        ``--job-id <job_id> --progress-file <file>`` appended, in the data
        slot. Returns ``{"success", "job_id", "status", "error"}``.

        The caller (the job's service) has resolved every setting once, into
        `args` (a child never reads settings) and `inputs`, the plain data the
        job's record and status keep: a build's inputs hold the workspaces
        root it was started against (`INPUTS_WORKSPACES_ROOT`). It resolved
        them from one reading of the saved settings
        (`start_from_one_reading`), which is checked here under the lock
        (`_slot_refusal_locked`).
        `owned_paths` are the job's staging, each by the removal rule
        (`_owned_path_problem`: its name carries the job id, in an
        `INCOMING` directory or directly in that recorded root).

        **The job's folders are kept apart here, once** (the write rule,
        2026-12-16): `folders` holds the data folders the job's arguments pass,
        by data location key, as the caller read them in its one reading, and
        `workspace` the one workspace an export reads. They are compared with
        each other and with every folder set, in effect or set and not in
        effect (`server_settings.command_folders_apart`, ``in_effect`` True),
        before the record is written and the child started; a write inside one
        of them is the folder's own decision (the anchor rule). *(Fix round 2 of
        the write rule, F9:)* so are the places the job writes below them, in
        the same comparison (`command_folders_apart`'s ``writes``): each owned
        path, for the folder of `folders` it lies in, and `writes`, the places
        the caller knows its child writes (``(key, place, words)``: a run's
        place in the workspace an import adds to, a role's folder); a folder
        mounted whole at one of them is seen there, which the folders alone
        never show. So the child,
        which the runner proves it started (`job_progress.started_by_runner`),
        keeps the places it was given and reads no setting, and a Settings
        change since does not change its choice.

        **Refused, nothing started and nothing removed**, when: `kind` is not
        a data job type; `job_id` is not this kind's or was used before;
        `args` already carry the runner's own flags; `inputs` are not plain
        data; an owned path breaks the rule; its folders overlap a folder they
        are kept apart from; the slots are closed; or the data slot is busy
        (named by the running job's noun). The GPU lock is never
        read: a data job needs no CUDA and no workspaces root of the runner's.
        **A refusal's status is job `job_id`'s own**, as `job_status` reads
        it: ``idle`` for a job that never started, never the status of
        another job (the one running, say); ``failed`` for one whose process
        could not be started.

        The child starts with SIGINT held until it builds its `JobProgress`
        (`_started_with_sigint_held`), so a cancel that lands while its
        interpreter starts ends it as a cancel.

        **Once started, the job owns its paths**: after any end but
        completed, the runner removes them once its process group is gone
        (a SIGKILLed child's too). With records open (`open_records`, the
        service) the record is written before the process is started, so a
        restart recovers the job; without (tests, the probe) its progress
        file is kept in a directory of the job's own, removed at its end."""
        kind_row = JOB_TYPES.get(kind)

        def answer(error: str) -> Dict[str, Any]:
            """A refusal, with job `job_id`'s own status (read outside the
            lock: a record may be read)."""
            known = self.job_status(job_id) if _job_id_kind(job_id) is not None else None
            return {"success": False, "job_id": job_id,
                    "status": known["status"] if known is not None else "idle",
                    "error": error}

        def refused(why: str) -> Dict[str, Any]:
            return answer(f"{why} Nothing was started.")

        if kind_row is None or kind_row.resource != DATA:
            return refused(f"{kind!r} is not a data job type.")
        if _job_id_kind(job_id) != kind:
            return refused(f"{job_id!r} is not a job id for a {kind} job "
                           "(`TrainingManager.new_job_id`).")
        args = list(args)
        if not all(isinstance(arg, str) for arg in args):
            return refused("The job's arguments are not all text.")
        if {"--job-id", "--progress-file"} & set(args):
            return refused("The job's arguments carry --job-id or --progress-file, which the "
                           "runner gives.")
        try:
            plain = _plain(inputs)
        except ValueError as exc:
            return refused(f"{str(exc)[0].upper()}{str(exc)[1:]}.")
        owned = [Path(path) if isinstance(path, (str, Path)) else path for path in owned_paths]
        for path in owned:
            problem = _owned_path_problem(path, job_id, plain)
            if problem:
                return refused(f"The job may not own that path: {problem}.")
        staged = [(key, Path(path), "The job's staging") for path in owned
                  if isinstance(path, Path)
                  for key, folder in folders.items()
                  if folder is not None and Path(folder) in path.parents]
        try:
            server_settings.command_folders_apart(
                folders, flags={},
                workspace=(workspace, server_settings.IN_EFFECT) if workspace else None,
                writes=[*staged, *writes])
        except server_settings.DirectoryRefused as exc:
            # The command's words start lowercase ("the transfer folder ..."); a
            # service answer is a sentence of its own.
            return refused(f"{str(exc)[:1].upper()}{str(exc)[1:]}")

        with self._lock:
            error = self._data_start_locked(kind_row, job_id, args, plain, owned)
            records = self._records
        if error:
            return answer(error)
        if records is not None:
            self._prune_records(records, kind)
        return {"success": True, "job_id": job_id, "status": "running", "error": None}

    def _data_start_locked(self, kind: JobType, job_id: str, args: List[str],
                           inputs: Dict[str, Any], owned: List[Path]) -> str:
        """`start_data_job`'s start, under the lock, its checks before it
        passed: why it was refused (a sentence ending "Nothing was
        started."), or "" once the job is started."""
        refusal = self._slot_refusal_locked(kind)
        if refusal:
            return refusal
        if self._known_locked(job_id):
            return (f"Job {job_id} was started before; each job has its own id. "
                    "Nothing was started.")
        records = self._records
        cleanup: List[Path] = []
        if records is not None:
            record_path: Optional[Path] = _record_path(records, job_id)
            progress = progress_file(records, job_id)
        else:
            record_path = None
            try:
                own = Path(tempfile.mkdtemp(prefix="shepherd-data-job-"))
            except OSError as exc:
                # Reached in the service when its records could not be opened at startup
                # (`src.api.main._open_job_records`): its class, never its text (N3, K00 §7
                # item 8).
                said, step = refusal_logged(exc, system_refusals.CREATE,
                                            f"A directory for the progress of job {job_id} "
                                            "could not be made")
                return (f"A directory for the job's progress could not be made ({said}). "
                        f"{step} Nothing was started.")
            cleanup.append(own)
            progress = progress_file(own, job_id)
        argv = [sys.executable, str(PROJECT_ROOT / kind.script), *args,
                "--job-id", job_id, "--progress-file", str(progress)]
        job, error = self._spawn_locked(kind, argv, inputs=inputs, cleanup=cleanup,
                                        sigint_held=True, job_id=job_id, owned_paths=owned,
                                        progress_path=progress, record_path=record_path)
        if job is None:
            for path in cleanup:
                _remove(path)
        return error

    def _known_locked(self, job_id: str) -> bool:
        """Whether `job_id` names a job this runner has seen: in memory, or a
        record kept on disk. Called under the lock."""
        if any(job.job_id == job_id for job in self._last.values()):
            return True
        return self._records is not None and _record_path(self._records, job_id).exists()

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """**Cancel exactly the job `job_id`**, whatever its type, through its
        type's one stop (SIGINT, then SIGTERM, then SIGKILL to its group),
        blocking until it has ended. Refused, nothing stopped, for a job that
        is not running here: one that has ended (its status said), one a
        record names but another service runs, and an id this service does
        not know. Returns ``{"success", "job_id", "status", "error"}``, plus
        what the stop said."""
        kind = _job_id_kind(job_id)
        with self._lock:
            running = next((job for job in self._slots.values()
                            if job is not None and job.job_id == job_id), None)
        if running is not None:
            result, _ = self._stop(running.kind.name, job_id)
            return {"job_id": job_id, "error": None, **result}
        status = self.job_status(job_id) if kind else None
        if status is None:
            return {"success": False, "job_id": job_id, "status": None,
                    "error": f"No job {job_id} is known to this service; nothing was "
                             "cancelled."}
        if status["status"] in OPEN_STATUSES:
            return {"success": False, "job_id": job_id, "status": status["status"],
                    "error": f"Job {job_id} is not run by this service (its record names "
                             "another); nothing was cancelled."}
        return {"success": False, "job_id": job_id, "status": status["status"],
                "error": f"{status['noun']} (job {job_id}) has already ended "
                         f"({status['status']}); nothing was cancelled."}

    def job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """**A data job's status**, from memory (the latest job of each type),
        else from its record; None for an id that names no job.
        ``{"job_id", "kind", "noun", "resource", "status", "started",
        "ended", "elapsed_seconds", "exit_code", "error_message", "inputs",
        "progress", "after_publish"}``: `progress` the child's last report
        (`src.utils.job_progress`), `after_publish` whether it reached its
        publish (so a job interrupted after it is complete). Times are UTC
        (``…Z``)."""
        kind = _job_id_kind(job_id)
        if kind is None:
            return None
        with self._lock:
            job = self._last.get(kind)
            if job is not None and job.job_id == job_id:
                return self._with_progress(job, self._data_status_locked(job))
            records = self._records
        if records is None:
            return None
        record = _read_record(_record_path(records, job_id))
        return None if record is None else self._status_of_record(records, record)

    def last_job(self, kind: str) -> Optional[Dict[str, Any]]:
        """The latest job of type `kind`, as `job_status` gives it: the one in
        memory, else the newest record of that type (after a restart); None
        before any."""
        with self._lock:
            job = self._last.get(kind)
            status = self._data_status_locked(job) if job is not None else None
            records = self._records
        if job is not None:
            return self._with_progress(job, status)
        if records is None:
            return None
        newest = max(self._records_of(records, kind),
                     key=lambda r: (str(r.get("started") or ""), r["job_id"]), default=None)
        return None if newest is None else self._status_of_record(records, newest)

    @staticmethod
    def _with_progress(job: _Job, status: Dict[str, Any]) -> Dict[str, Any]:
        """`status` with a running job's progress, read from its file now
        (outside the runner's lock); an ended job's was read once, as it
        ended, and is already there."""
        if status["progress"] is None and job.progress_path is not None \
                and status["status"] in BUSY_STATUSES:
            progress = read_progress(job.progress_path)
            status = {**status, "progress": progress,
                      "after_publish": bool(progress and progress.get("stage") == PUBLISHED)}
        return status

    def _data_status_locked(self, job: _Job) -> Dict[str, Any]:
        """`job_status`'s answer for a job in memory, its progress the one
        read as it ended (`_with_progress` adds a running job's). Called under
        the lock."""
        progress = job.progress
        elapsed = ((job.ended or datetime.now()) - job.started).total_seconds()
        return {"job_id": job.job_id, "kind": job.kind.name, "noun": job.kind.noun,
                "resource": job.kind.resource, "status": job.status,
                "started": _utc(job.started), "ended": _utc(job.ended),
                "elapsed_seconds": elapsed, "exit_code": job.exit_code,
                "error_message": job.error_message, "inputs": copy.deepcopy(job.inputs),
                "progress": copy.deepcopy(progress),
                "after_publish": bool(progress and progress.get("stage") == PUBLISHED)}

    @staticmethod
    def _status_of_record(records: Path, record: Mapping[str, Any]) -> Dict[str, Any]:
        """`job_status`'s answer for a job known only by its record (a restart
        since, or an older job): its progress read from beside it; a type
        this build no longer has is named by its type's name; its error
        message by the tail's rule (`stored_output`: an older service's may
        hold a traceback)."""
        kind = JOB_TYPES.get(record.get("kind"))
        progress = read_progress(progress_file(records, record["job_id"]))
        elapsed = None
        try:
            began = datetime.strptime(str(record.get("started")), "%Y-%m-%dT%H:%M:%SZ")
            until = (datetime.strptime(str(record["ended"]), "%Y-%m-%dT%H:%M:%SZ")
                     if record.get("ended") else datetime.now(timezone.utc).replace(tzinfo=None))
            elapsed = (until - began).total_seconds()
        except ValueError:
            pass
        return {"job_id": record["job_id"], "kind": record.get("kind"),
                "noun": kind.noun if kind else str(record.get("kind")),
                "resource": record.get("resource"), "status": record.get("status"),
                "started": record.get("started"), "ended": record.get("ended"),
                "elapsed_seconds": elapsed, "exit_code": record.get("exit_code"),
                "error_message": stored_output(str(record["job_id"]), record.get("error_message")),
                "inputs": copy.deepcopy(record.get("inputs")), "progress": progress,
                "after_publish": bool(progress and progress.get("stage") == PUBLISHED)}

    @staticmethod
    def _records_of(records: Path, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """Every readable record in `records` (of type `kind`, when given)."""
        try:
            names = sorted(os.listdir(records))
        except OSError:
            return []
        found = []
        for name in names:
            if not name.endswith(".json") or name.endswith(".progress.json"):
                continue
            record = _read_record(Path(records) / name)
            if record is not None and (kind is None or record.get("kind") == kind):
                found.append(record)
        return found

    def _prune_records(self, records: Path, kind: str) -> None:
        """Keep the newest `RECORDS_KEPT` records of `kind`: an older one that
        has ended goes, with its progress file; an open one is never removed."""
        ended = [record for record in self._records_of(records, kind)
                 if record.get("status") not in OPEN_STATUSES]
        ended.sort(key=lambda r: (str(r.get("started") or ""), r["job_id"]), reverse=True)
        for record in ended[RECORDS_KEPT:]:
            for path in (_record_path(records, record["job_id"]),
                         progress_file(records, record["job_id"])):
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("An old job record could not be removed: %s (%s)", path, exc)

    def _end_data_job(self, job: _Job, returncode: Optional[int], ended: datetime,
                      status: str, error: Optional[str]) -> None:
        """What a data job leaves when its process group is gone, before its
        slot is free: its progress read once (kept with the job), the paths it
        owned removed after any end but completed (by the removal rule,
        against the root its own inputs record), and its record closed. Never
        raises: the monitor frees the slot whatever happens here."""
        try:
            if job.progress_path is not None:
                job.progress = read_progress(job.progress_path)
            if status != "completed":
                _remove_owned(job.owned_paths, job.job_id, job.inputs)
            if job.record_path is not None:
                record = _read_record(job.record_path) or {
                    "format": RECORD_FORMAT, "job_id": job.job_id, "kind": job.kind.name,
                    "resource": job.kind.resource, "owner_pid": os.getpid(),
                    "owner_identity": _process_identity(os.getpid()),
                    "pid": job.process.pid if job.process else None,
                    "started": _utc(job.started), "inputs": job.inputs,
                    "owned_paths": [str(path) for path in job.owned_paths]}
                self._close_record(job.record_path, {
                    **record, "status": status, "ended": _utc(ended), "exit_code": returncode,
                    "error_message": error})
        except Exception:  # noqa: BLE001 - the slot must be freed whatever happened
            logger.exception("Ending the data job %s failed", job.job_id)

    def open_records(self, directory: Optional[Path]) -> List[str]:
        """**At the service's startup** (`src.api.main`'s lifespan, after the
        slots open): keep data jobs' records in `directory`
        (`job_records_directory`; None keeps none), and recover what a service
        that died left there. Every record in ``starting``, ``running`` or
        ``stopping`` whose owner is gone (`_owner_gone`: not alive, or its pid
        given to another process since; never this process's own) becomes
        ``interrupted``: the paths it owned are removed, by the removal rule
        against the root its own inputs record, and its words say whether it
        had published (`INTERRUPTED_AFTER_PUBLISH`, from its progress). Nothing
        is relaunched. A record a live owner holds (a second service started by
        hand) is left as it is. Returns the ids marked interrupted.

        Raises:
            OSError: `directory` cannot be created.
        """
        if directory is None:
            with self._lock:
                self._records = None
            return []
        directory = ensure_directory(Path(directory))
        with self._lock:
            self._records = directory
        interrupted: List[str] = []
        for record in self._records_of(directory):
            if record.get("status") not in OPEN_STATUSES or not _owner_gone(record):
                continue
            job_id = record["job_id"]
            _remove_owned(record.get("owned_paths") or [], job_id, record.get("inputs") or {})
            progress = read_progress(progress_file(directory, job_id))
            published = bool(progress and progress.get("stage") == PUBLISHED)
            self._close_record(_record_path(directory, job_id), {
                **record, "status": "interrupted", "ended": _utc(datetime.now()),
                "error_message": INTERRUPTED_AFTER_PUBLISH if published else INTERRUPTED})
            logger.warning("Job %s (%s) was left %s by a service that is gone: it is marked "
                           "interrupted%s.", job_id, record.get("kind"), record.get("status"),
                           ", after its publish" if published else ", and its staging removed")
            interrupted.append(job_id)
        for kind in {record.get("kind") for record in self._records_of(directory)}:
            if isinstance(kind, str):
                self._prune_records(directory, kind)
        return interrupted

    def remove_leftovers(self, kind: str) -> int:
        """**Remove the staging that ended jobs of `kind` left behind and that
        is there again**, and say how many paths were removed: a package
        export's ``<transfer>/.incoming/<job_id>`` stays on a drive pulled
        while the export ran (the runner's removal at its end found nothing),
        and is there again once the drive is plugged back in
        (`docs/working/packages/SPEC.md` B.1 step 3, C.5). Only records this
        service keeps (`open_records`) are read, only ended ones (never a job
        that is starting, running or stopping, here or in another service),
        and each owned path is removed by the one removal rule against the
        root its own record names (`_remove_owned`, `_owned_path_problem`):
        a path the rule does not admit is left, and said. Without records,
        nothing is known and 0 is returned.

        **A removal keeps the write rule** (fix round 1 of the write rule, F5;
        `server_settings.write_apart`): each leftover is removed only where
        Settings would allow the folder its kind stages in (`LEFTOVER_KEYS`: a
        package's, the transfer folder); one in a place the rule refuses is left,
        and said. *(Fix round 2, F11:)* an export's start makes the rule's
        comparison of all its folders before it calls this
        (`packages._export_kept_apart`), so a start the rule refuses, for
        whichever folder, has removed nothing.

        Raises:
            ValueError: `kind` is not a data job type whose staging is swept.
        """
        kind_row = JOB_TYPES.get(kind)
        key = LEFTOVER_KEYS.get(kind)
        if kind_row is None or kind_row.resource != DATA or key is None:
            raise ValueError(f"{kind!r} is not a data job type of this runner whose "
                             "staging is swept.")
        with self._lock:
            records = self._records
        if records is None:
            return 0
        removed = 0
        for record in self._records_of(records, kind):
            if record.get("status") in OPEN_STATUSES:
                continue
            there = []
            for path in record.get("owned_paths") or []:
                if not (isinstance(path, str) and os.path.lexists(path)):
                    continue
                try:
                    server_settings.write_apart(key, path, what="An ended job's staging")
                except server_settings.DirectoryRefused as exc:
                    logger.warning("Job %s: an owned path is not removed: %s",
                                   record["job_id"], exc)
                    continue
                there.append(path)
            if not there:
                continue
            _remove_owned(there, record["job_id"], record.get("inputs") or {})
            removed += sum(1 for path in there if not os.path.lexists(path))
        return removed

    # =========================================================================
    # Stop, by job type
    # =========================================================================

    def stop(self, job_type: str) -> Dict[str, Any]:
        """Stop the running job of `job_type`: SIGINT (CTRL_BREAK_EVENT on
        Windows) to its main process, up to `STOP_GRACE_SECONDS`; then SIGTERM
        to its process group, up to `TERMINATE_GRACE_SECONDS`; then SIGKILL to
        the group. Blocks until the main process has ended and its monitor has
        ended the rest of the group and recorded how the job ended (routes call
        it from a thread); "stopped" means no process of the job is left.

        **Refused across types**: a training stop never stops a test run, nor
        the reverse. **Refused when the process has already ended on its own**
        (its monitor is still reading what it left): the stop is not what ended
        it, so the job keeps the status its own ending gives, and the refusal
        says which, once its monitor has recorded it.
        """
        return self._stop(job_type)[0]

    def _stop(self, job_type: str,
              job_id: Optional[str] = None) -> Tuple[Dict[str, Any], Optional[_Job]]:
        """`stop`, with the job it reached (None when it reached none), so a
        caller reads that job's result rather than whichever job is latest.

        **With `job_id`, only that job** (A08): a request bound to the job a
        page showed is refused when that job is no longer the one in its slot,
        so a late Cancel or Stop never reaches a job started since; without
        it, the job of `job_type` holding its slot, as before."""
        kind = JOB_TYPES[job_type]
        with self._lock:
            job = self._slots[kind.resource]
            if job is None or job.kind.name != job_type:
                which = "GPU" if kind.resource == GPU else "data"
                other = (f": the {which} job running is {job.kind.noun.lower()}, which this "
                         "stop does not reach" if job is not None else "")
                refusal = kind.none_running + other
                last = self._last.get(job_type)
                if job_id is not None and last is not None and last.job_id == job_id:
                    refusal = (f"{kind.noun} (job {job_id}) has already ended "
                               f"({last.status}); nothing was stopped.")
                return {"success": False, "error": refusal,
                        "status": self._status_locked(job_type)}, None
            if job_id is not None and job.job_id != job_id:
                return {"success": False, "status": self._status_locked(job_type),
                        "error": f"{kind.noun} (job {job_id}) is no longer running; the one "
                                 f"running now (job {job.job_id}) was started since and is not "
                                 "stopped by this request."}, None
            if job.status != "running":
                return {"success": False, "error": f"{kind.noun} is already stopping.",
                        "status": job.status}, None
            cancelled: List[str] = []
            if job.child is not None and self._finetune is not None:
                # A stop reaches the Fine-tune start: the queued children never
                # start, also when the running one ended on its own meanwhile.
                cancelled = [child.task for child in self._finetune.queued()]
                self._finetune.cancelled = True
                self._finetune.end_queued("cancelled", "Cancelled: the training was stopped.")
            process = job.process
            ended_on_its_own = process.poll() is not None
            if not ended_on_its_own:
                job.status = "stopping"
                job.stop_requested = True
                if job.child is not None:
                    job.child.status = "stopping"

        if ended_on_its_own:
            ended = self._ended_before_stop(job, process)
            if cancelled:
                # What this stop did: the running child had ended, and the
                # queued ones will not start.
                return {"success": True, "status": ended["status"],
                        "cancelled_children": cancelled,
                        "message": f"{ended['error']} The queued children "
                                   f"({', '.join(cancelled)}) were cancelled."}, job
            return ended, job

        logger.info("Stopping %s job %s (PID: %s)...", job_type, job.job_id, process.pid)
        try:
            self._end_process(job, process)
        except OSError as e:
            # Its text in the service log only; the reader is told in words, the exception's
            # type as the reference (the WebUI skill's §9b; RAW-STOP-1, the review of LR3a).
            logger.error("Error stopping %s job %s: %s", job_type, job.job_id, e)
            said = (f"{kind.noun}'s process could not be sent the stop signal; Ref: "
                    f"{type(e).__name__}. It may still be running and keeps "
                    f"{_SLOT_WORDS[kind.resource]} until it ends.")
            with self._lock:
                job.error_message = said
            # The process may still run: it keeps the slot, as "stopping", until
            # its monitor sees it end.
            return {"success": False, "error": said, "status": job.status}, job

        slot = _SLOT_WORDS[kind.resource]
        if process.poll() is None:
            return {"success": False, "status": "stopping",
                    "error": f"{kind.noun} did not end after SIGKILL; it keeps {slot} "
                             "until it does."}, job
        # Its main process ended: the monitor ends what is left of its process
        # group, records how the job ended and reads what a test run left.
        # Stopped only once that is done; until then the job keeps the slot.
        if not job.done.wait(timeout=RESULT_WAIT_SECONDS):
            return {"success": False, "status": "stopping",
                    "error": f"{kind.noun}'s main process has ended, but the rest of its "
                             "process group is still being ended, or what it left read; it "
                             f"keeps {slot} until that is done."}, job
        with self._lock:
            status = job.status
        logger.info("%s job %s ended: %s", job_type, job.job_id, status)
        # A Fine-tune start's queued children this stop cancelled are named on
        # this path too, as when the child had ended on its own.
        return ({"success": True, "status": status,
                 **({"cancelled_children": cancelled} if cancelled else {})}, job)

    def _ended_before_stop(self, job: _Job, process: subprocess.Popen) -> Dict[str, Any]:
        """The refusal of a stop that reached a job whose process had already
        ended on its own, once its monitor has recorded how (up to
        `RESULT_WAIT_SECONDS`)."""
        recorded = job.done.wait(timeout=RESULT_WAIT_SECONDS)
        with self._lock:
            status = job.status
        said = (f"{job.kind.noun} (job {job.job_id}) had already ended on its own "
                f"({status + ', ' if recorded else ''}exit code {process.returncode}) before "
                "this stop arrived; nothing was stopped.")
        if not recorded:
            said += (" Its monitor is still ending what is left of its process group, or "
                     f"reading what it left; the job keeps {_SLOT_WORDS[job.kind.resource]} "
                     "until then.")
        logger.info("Stop of %s job %s refused: %s", job.kind.name, job.job_id, said)
        return {"success": False, "error": said, "status": status}

    @staticmethod
    def _end_process(job: _Job, process: subprocess.Popen) -> None:
        """The stop's escalation. SIGINT (CTRL_BREAK_EVENT on Windows) to the
        job's main process only: its graceful stop. Then SIGTERM and SIGKILL to
        its whole process group (`_terminate`), so a forked worker that shares
        the GPU lock's open file ends with it. Returns once the main process
        has ended or SIGKILL was sent; the monitor ends what is left of the
        group (`_end_group`)."""
        if TrainingManager._interrupt(job, process):
            try:
                process.wait(timeout=STOP_GRACE_SECONDS)
                return
            except subprocess.TimeoutExpired:
                logger.warning("%s job %s did not stop gracefully, terminating...",
                               job.kind.name, job.job_id)
        TrainingManager._terminate(job, process, kill=False)
        job.stop_signal = "SIGTERM"
        try:
            process.wait(timeout=TERMINATE_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            pass
        TrainingManager._terminate(job, process, kill=True)
        job.stop_signal = "SIGKILL"
        try:
            process.wait(timeout=KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            logger.error("%s job %s did not end after SIGKILL", job.kind.name, job.job_id)

    @staticmethod
    def _interrupt(job: _Job, process: subprocess.Popen) -> bool:
        """The graceful signal to the job's main process: SIGINT, or on Windows
        CTRL_BREAK_EVENT to its console process group. False when it could not
        be sent: a backend with no console cannot send CTRL_BREAK_EVENT
        (`os.kill` raises OSError there), and the stop goes on to terminate."""
        if sys.platform != "win32":
            process.send_signal(signal.SIGINT)
            job.stop_signal = "SIGINT"
            return True
        try:  # pragma: no cover - the backend is untested on Windows
            process.send_signal(signal.CTRL_BREAK_EVENT)
        except OSError as exc:  # pragma: no cover - Windows
            logger.warning("%s job %s: CTRL_BREAK_EVENT could not be sent (%s); "
                           "terminating it", job.kind.name, job.job_id, exc)
            return False
        job.stop_signal = "CTRL_BREAK_EVENT"  # pragma: no cover - Windows
        return True  # pragma: no cover - Windows

    @staticmethod
    def _terminate(job: _Job, process: subprocess.Popen, *, kill: bool) -> None:
        """SIGTERM (SIGKILL with `kill`) to the job's process group; without a
        group (Windows, a stand-in) `terminate()` / `kill()` of its main
        process, which on Windows is TerminateProcess and ends that process
        only."""
        if job.group is None:
            if kill:
                process.kill()
            else:
                process.terminate()
            return
        _signal_group(job.group, signal.SIGKILL if kill else signal.SIGTERM)

    @staticmethod
    def _end_group(job: _Job) -> None:
        """Once the job's main process has been waited for: end what is left of
        its process group, SIGTERM then SIGKILL, and return only when nothing
        of it is left, so the slot and the job's final status mean that the
        whole job has ended, forked processes too (P2-3). A job that ended
        by itself normally leaves none; one that was killed, or crashed, may. A group that
        SIGKILL cannot end keeps the slot, as a main process would (the
        monitor's `wait` has no limit either)."""
        group = job.group
        if group is None:
            return
        deadline = time.monotonic() + _GROUP_SETTLE_SECONDS
        while _group_left(group):
            if time.monotonic() >= deadline:
                break
            time.sleep(_GROUP_POLL_SECONDS)
        else:
            return
        logger.warning("%s job %s: its main process has ended and processes of its group "
                       "remain (forked workers, say); ending them", job.kind.name, job.job_id)
        for sig, grace in ((signal.SIGTERM, TERMINATE_GRACE_SECONDS),
                           (signal.SIGKILL, KILL_GRACE_SECONDS)):
            if not _signal_group(group, sig):
                return
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if not _group_left(group):
                    return
                time.sleep(_GROUP_POLL_SECONDS)
        logger.error("%s job %s: processes of its group did not end after SIGKILL; it keeps "
                     "%s until they do", job.kind.name, job.job_id, _SLOT_WORDS[job.kind.resource])
        while _group_left(group):
            time.sleep(0.5)

    def end_running_jobs(self) -> List[Dict[str, Any]]:
        """**Stopping the backend stops its jobs** (the owner's decision of
        2026-10-22): the job holding each slot, whatever its type, stopped
        through its own stop (SIGINT, then SIGTERM, then SIGKILL to its group;
        bound to its id), or, when an operator's stop is already ending it,
        waited for, bounded by the same escalation. **The slots' jobs are
        stopped in parallel**, each in a thread of its own, so a GPU job and a
        data job together take no longer than `END_ACTIVE_JOB_SECONDS`, which
        the service unit's TimeoutStopSec covers. `src.api.main` calls it once
        per shutdown, after closing the slots (`close`): when a shutdown signal
        arrives, or at the lifespan's end when no signal began it, so a
        backend stopped by Ctrl-C, a closed terminal, SIGTERM or the service
        manager ends its jobs, open connections or not. Returns what happened
        to each job (``job_type``, ``job_id``, ``success``, ``status``, and a
        stop's ``error``), the GPU slot's first; an empty list when no job held
        a slot. Blocks; call it from a thread."""
        with self._lock:
            jobs = [job for job in self._slots.values() if job is not None]
        answers: List[Dict[str, Any]] = [{} for _ in jobs]

        def end(index: int, job: _Job) -> None:
            said: Dict[str, Any] = {"job_type": job.kind.name, "job_id": job.job_id}
            with self._lock:
                status = job.status
            if status == "running":
                answers[index] = {**said, **self._stop(job.kind.name, job.job_id)[0]}
                return
            ended = job.done.wait(timeout=END_ACTIVE_JOB_SECONDS)
            with self._lock:
                status = job.status
            answers[index] = {**said, "success": ended, "status": status}

        threads = [threading.Thread(target=end, args=(index, job), daemon=True,
                                    name=f"{job.kind.name}-shutdown-stop")
                   for index, job in enumerate(jobs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return answers

    # =========================================================================
    # The monitor
    # =========================================================================

    @staticmethod
    def _drain(job: _Job) -> None:
        """Read the job's output until it closes (so the pipe never fills): each
        line whole to the service log under the job's id, and the job's tail by
        the one rule of what a tail keeps (`OutputTail`: a traceback becomes one
        line naming its type)."""
        stream = job.process.stdout
        tail = OutputTail(job.job_id)
        try:
            for line in iter(stream.readline, ""):
                text = line.rstrip("\r\n")
                logger.info("[%s %s] %s", job.kind.name, job.job_id, text)
                kept = [kept[:_MAX_LINE_CHARS] for kept in tail.feed(text)]
                if kept:
                    with job.log_lock:
                        job.log.extend(kept)
        except (OSError, ValueError):
            pass
        finally:
            kept = tail.close()
            if kept:
                with job.log_lock:
                    job.log.extend(kept)

    def _monitor(self, job: _Job) -> None:
        """Wait for the job's own process (never another job's), end what is
        left of its process group, read what it left, and record how it ended;
        its slot is free only then. For a data job, also before the slot is
        free: its progress read once, the paths it owned removed after any end
        but completed (once its process group is gone, so a SIGKILLed child's
        staging goes too), and its record closed (`_end_data_job`)."""
        returncode: Optional[int] = None
        outcome: Optional[Dict[str, Any]] = None
        try:
            reader = threading.Thread(target=self._drain, args=(job,), daemon=True,
                                      name=f"{job.kind.name}-output")
            reader.start()
            returncode = job.process.wait()
            # The rest of its process group, before its output is read to the
            # end: a forked worker holds the pipe open as long as it lives.
            self._end_group(job)
            reader.join(timeout=OUTPUT_GRACE_SECONDS)
            if job.kind.name == "test":
                outcome = self._test_outcome(job, returncode)
        except Exception:  # noqa: BLE001 - the slot must be freed whatever happened
            # Its text in the log only (the WebUI skill's §9b): the summary is shown on Test.
            logger.exception("Monitoring %s job %s failed", job.kind.name, job.job_id)
            outcome = {"report_dir": None, "report": None, "kept": None, "registered": None,
                       "summary": f"What this run left cannot be checked ({UNEXPECTED_IN_LOG})."} \
                if job.kind.name == "test" else None
        finally:
            ended = datetime.now()
            with self._lock:
                status = self._final_status(job, returncode)
                error = job.error_message
                if status == "failed" and error is None:
                    error = self._failure_text(job, returncode)
            if job.kind.resource == DATA:
                self._end_data_job(job, returncode, ended, status, error)
            with self._lock:
                job.exit_code = returncode
                job.ended = ended
                job.outcome = outcome
                job.status = status
                if job.error_message is None:
                    job.error_message = error
                if self._slots.get(job.kind.resource) is job:
                    self._slots[job.kind.resource] = None
                if job.child is not None:
                    # The next child starts here, under the lock that freed the
                    # slot, so no other start comes between two children. What
                    # fails in starting it is the children's, never the
                    # monitor's: this job's cleanup and ending still happen.
                    try:
                        self._child_ended_locked(job)
                    except Exception:  # noqa: BLE001 - its text in the log only (§9b)
                        logger.exception("Starting the next finetune child failed")
                        if self._finetune is not None:
                            self._finetune.end_queued(
                                "refused",
                                f"The next child could not be started ({UNEXPECTED_IN_LOG}).")
            for path in job.cleanup:
                _remove(path)
            job.done.set()
            logger.info(f"{job.kind.name.capitalize()} process ended (code={returncode}, "
                        f"status={job.status})")

    @staticmethod
    def _final_status(job: _Job, returncode: Optional[int]) -> str:
        if job.stop_requested:
            # An operator's stop: training is "stopped" whatever the exit code
            # (contract M3a; its snapshot says how the stage stood). A test run
            # is "cancelled" only when the stop can have ended it; one that
            # ended on its own as the cancel arrived keeps that ending
            # (completed, or failed with its failure text): calling it
            # cancelled would not be true, and would hide a failure. A data job
            # likewise: its child exits 130 on a cancel (or by the SIGINT,
            # -2), also one that landed while its interpreter started (held
            # until its JobProgress takes it, `_started_with_sigint_held`),
            # and 0 once it has published (publishing is its commit point,
            # after which it ignores SIGINT), so a cancel that came too late
            # reads completed.
            if job.kind.resource == DATA:
                if TrainingManager._data_ended_by_stop(returncode):
                    return job.kind.stopped_status
            elif job.kind.name != "test" or TrainingManager._ended_by_stop(returncode):
                return job.kind.stopped_status
        return "completed" if returncode == 0 else "failed"

    @staticmethod
    def _data_ended_by_stop(returncode: Optional[int]) -> bool:
        """Whether a data job's exit status can be a stop's doing: the
        child's own cancelled exit (130, the SIGINT it was sent), or a signal's
        (SIGINT, SIGTERM, SIGKILL), or not waited for (None). An ordinary
        status of 1 or 2 is never a stop's: the SIGINT that would end the
        interpreter's start that way is held until the child takes it
        (`_started_with_sigint_held`)."""
        return returncode is None or returncode == 130 or returncode < 0

    @staticmethod
    def _ended_by_stop(returncode: Optional[int]) -> bool:
        """Whether a test run's exit status can be a stop's doing.

        On POSIX, only a signal's: measure_scorer turns the stop's SIGINT into
        one "cancelled" line and then ends itself by SIGINT (the signal's
        default action, `_exit_as_program`), as SIGTERM and SIGKILL end it by
        theirs, and a status of 0 or more is the run's own ending. That holds
        for a stop that lands while the run's interpreter still starts too:
        the run is started with SIGINT blocked (`_started_with_sigint_held`),
        so the signal waits for measure_scorer's handler instead of ending the
        start with status 1 or 2 (K8-13). Windows
        has no signal statuses (CTRL_BREAK_EVENT and TerminateProcess end it
        with a positive code), so there any status but 0 is taken as the
        stop's. None (the process was not waited for) is taken as the stop's.
        """
        if returncode is None:
            return True
        if sys.platform == "win32":  # pragma: no cover - the backend is untested on Windows
            return returncode != 0
        return returncode < 0

    @staticmethod
    def _failure_text(job: _Job, returncode: Optional[int]) -> str:
        # Filter out Intel MKL/Fortran noise from error output
        filtered = [
            line for line in job.tail(20)
            if "forrtl:" not in line
            and "KERNELBASE" not in line
            and "KERNEL32" not in line
            and "ntdll.dll" not in line
            and "Unknown               Unknown  Unknown" not in line
        ]
        tail = "\n".join(filtered) if filtered else ""
        how = (f"Process ended by {_signal_name(returncode)}"
               if isinstance(returncode, int) and returncode < 0
               else f"Process exited with code {returncode}")
        return how + (f"{LAST_OUTPUT}{tail}" if tail else "")

    def _test_outcome(self, job: _Job, returncode: int) -> Dict[str, Any]:
        """What a test run left, read from the disk once its process ended,
        whatever its exit status: the publication contract decides, never the
        exit code alone.

        **The run says what it published** in its outcome file (`--outcome`,
        a new file in its job directory, written as soon as its report is
        published and again at the end): the report and the digest of the
        bytes it published. **Whether that report is kept, and whether it is
        registered,** is then read from the report store and the ledger by the
        registration's one helper (`registration.report_state`, given that
        digest), never from the outcome file or the exit status alone.

        **No outcome file means no report was published**, with one check
        that keeps it true: a run that stopped or failed between publishing
        its report and writing the file leaves a report directory and no
        outcome. So the version's report store is listed too; a run directory
        for this checkpoint that appeared during the run is read as above
        (two or more cannot be told apart, and neither is claimed).
        """
        base: Dict[str, Any] = {"report_dir": None, "report": None, "kept": None,
                                "registered": None, "run_outcome": None}
        path = job.outcome_path
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return self._outcome_without_file(job, base)
        except OSError as exc:
            return {**base, "summary": f"The run's outcome file {path} cannot be read ({exc}), "
                                       "so what it left cannot be checked."}
        try:
            run_outcome = json.loads(raw.decode("utf-8"))
            report, published = run_outcome["report"], run_outcome["report_sha256"]
            if not (isinstance(report, str) and report
                    and isinstance(published, str) and _SHA256.fullmatch(published)):
                raise ValueError("it names no report and published digest")
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            return {**base, "summary": f"The run's outcome file {path} is not one this runner "
                                       f"reads ({type(exc).__name__}: {exc}), so what it left "
                                       "cannot be checked."}
        return self._report_outcome(job, Path(report), published, run_outcome, base)

    def _outcome_without_file(self, job: _Job, base: Dict[str, Any]) -> Dict[str, Any]:
        """A run that wrote no outcome file: no report was published, unless a
        report directory for its checkpoint appeared in the store meanwhile."""
        reports = job.reports_dir
        sha12 = job.inputs["checkpoint_sha256"][:12]
        try:
            after = _report_names(reports)
        except OSError as exc:
            return {**base, "summary": f"The run wrote no outcome file, and the report store "
                                       f"{reports} cannot be listed ({exc}), so whether it "
                                       "published a report cannot be checked."}
        new = sorted(name for name in after - job.reports_before if f"-{sha12}-" in name)
        if not new:
            return {**base, "kept": False, "registered": False,
                    "summary": f"No report was published: the run wrote no outcome file and "
                               f"created no report directory under {reports}, so it kept and "
                               "registered nothing."}
        if len(new) > 1:
            return {**base, "summary": f"The run wrote no outcome file, and {len(new)} report "
                                       f"directories for this checkpoint appeared during it "
                                       f"({', '.join(new)}); which one is this run's cannot be "
                                       "told, so neither is claimed."}
        from src.evaluation.cohort_registry import REPORT_FILE

        return self._report_outcome(job, reports / new[0] / REPORT_FILE, None, None, base)

    def _report_outcome(self, job: _Job, report: Path, published: Optional[str],
                        run_outcome: Optional[Dict[str, Any]],
                        base: Dict[str, Any]) -> Dict[str, Any]:
        """Kept and registered for the report this run published (`published`,
        from its outcome file) or left without an outcome (`published` None),
        from the registration's helper, and the summary that says so. Both are
        read once, as the run ends, and the summary says them as that moment's
        reading: a report registered later reads so in the Test page's Result,
        not here (the M5 close-out, 2026-10-25).

        **Registered means this run's own record** (policy rev 16, K8-6r.2):
        the helper finds the record naming this run with these bytes, never a
        record that only holds the same bytes. Another run's byte-identical
        report reads not registered, and so does a run whose bytes only a
        record merged before each run had its own record holds: the helper's
        reason then carries that possible overlap, which this summary repeats."""
        from src.evaluation.registration import USAGE_HISTORY_NOT_WRITTEN

        state = self._report_state(report, checkpoint=Path(job.inputs["checkpoint"]),
                                   expected_sha256=published)
        kept = _STATE_ANSWER.get(state.kept)
        registered = _STATE_ANSWER.get(state.registered)
        run_dir = report.parent
        said = ("" if run_outcome is not None else
                f"The run wrote no outcome file, but a report directory for this checkpoint "
                f"appeared during it: {run_dir}. ")
        if kept is True:
            said += f"When the run ended, a report was kept at {run_dir}; " + (
                f"it was registered (at that time: {state.why_registered})." if registered is True
                else f"it was not registered (at that time: {state.why_registered})."
                if registered is False
                else f"whether it was registered could not be checked (at that time: "
                     f"{state.why_registered}).")
        elif kept is False:
            said += (f"The run published a report at {report}, but when it ended the report was "
                     f"not kept: {state.why_kept}." if run_outcome is not None
                     else f"When the run ended, no report was kept in {run_dir} "
                          f"({state.why_kept}).")
        else:
            said += (f"When the run ended, whether the report at {report} was kept could not be "
                     f"checked ({state.why_kept}).")
        registration = (run_outcome or {}).get("registration")
        why = registration.get("why") if isinstance(registration, dict) else None
        refused_itself = (isinstance(registration, dict) and registration.get("requested") is True
                          and registration.get("registered") is False)
        if registered is True and refused_itself and isinstance(why, str) and why:
            # The record found names this run and these bytes (K8-6r.2), so
            # this run's report was registered meanwhile by another entry
            # point while this run's own attempt was refused (M5-3 review
            # EVAL-2): both are said, never the record alone.
            said += (f" This run's own registration was refused: {why}"
                     + ("" if why.endswith(".") else ".")
                     + " The record found names this run and these report bytes, so this "
                       "run's report was registered meanwhile by another registration of it; "
                       "that says nothing of this run's refusal.")
        elif isinstance(why, str) and why and (
                registered is not True or USAGE_HISTORY_NOT_WRITTEN in why):
            # Not registered: the run's own why. Registered, but the usage
            # history was not written (K8-6r.1; policy rev 16): the run's own
            # words say so, the record standing.
            said += f" The run said of its registration: {why}"
            said += "" if why.endswith(".") else "."
        if run_outcome is not None and run_outcome.get("complete") is False:
            said += (" Its outcome file is the one written when the report was published: the "
                     "run did not get as far as writing it again at its end.")
        if job.stop_signal in ("SIGTERM", "SIGKILL"):
            said += (f" The run was ended by {job.stop_signal}, so staged files (*.tmp) may be "
                     f"left in {run_dir}")
            if job.inputs.get("record"):
                said += (f", and, as it was registering the report, in {_ledger_dir(job)} "
                         "beside the checkpoint's ledger")
            said += "."
        return {**base, "report_dir": str(run_dir), "report": str(report), "kept": kept,
                "registered": registered, "run_outcome": run_outcome, "summary": said}

    # =========================================================================
    # Status & Metrics
    # =========================================================================

    def get_job_status_word(self, job_type: str) -> str:
        """The status of the latest job of `job_type` ("idle" before any)."""
        with self._lock:
            return self._status_locked(job_type)

    def job_state(self, job_type: str) -> Tuple[Optional[str], str, bool]:
        """The latest job of `job_type`: its id, its status and whether it is a Fine-tune
        start's child (`start_finetune`: a training job that page started), ``(None, "idle",
        False)`` before any; read under the lock alone, no file: what a poll that runs on every
        page reads (the WebUI's notices for a job that changed while the reader was elsewhere,
        each page's for the jobs it starts)."""
        with self._lock:
            job = self._last.get(job_type)
            if job is None:
                return None, "idle", False
            return job.job_id, job.status, job.child is not None

    @staticmethod
    def _job_fields(job: Optional[_Job]) -> Dict[str, Any]:
        if job is None:
            return {"status": "idle", "job_id": None, "pid": None, "start_time": None,
                    "end_time": None, "elapsed_seconds": None, "exit_code": None,
                    "error_message": None}
        elapsed = None
        if job.status in BUSY_STATUSES:
            elapsed = (datetime.now() - job.started).total_seconds()
        return {
            "status": job.status,
            "job_id": job.job_id,
            "pid": job.process.pid if job.process else None,
            "start_time": job.started.isoformat(),
            "end_time": job.ended.isoformat() if job.ended else None,
            "elapsed_seconds": elapsed,
            "exit_code": job.exit_code,
            "error_message": job.error_message,
        }

    def get_test_status(self) -> Dict[str, Any]:
        """The latest test run: its status, what it was given, its exit status
        and what that status means, and what it left (`outcome`: the report,
        kept, registered, read from the disk once it ended)."""
        with self._lock:
            job = self._last.get("test")
            result = self._job_fields(job)
            result["inputs"] = dict(job.inputs) if job is not None else None
            result["outcome"] = dict(job.outcome) if job is not None and job.outcome else None
            code = job.exit_code if job is not None else None
        result["exit_meaning"] = (
            None if code is None
            else f"ended by {_signal_name(code)}" if code < 0
            else _TEST_EXIT_MEANING.get(code, "an exit status measure_scorer does not define"))
        result["gpu"] = self.gpu_state()
        return result

    def get_log(self, job_type: str, job_id: Optional[str] = None) -> Dict[str, Any]:
        """The latest `job_type` job's own output tail (up to `LOG_TAIL_LINES`
        lines, stdout and stderr merged): ``{"job_type", "job_id", "lines"}``.

        With `job_id`, that job's tail, or a refusal: the same three keys with
        no lines and an ``error`` that says why (only the latest job of each
        type keeps its tail, in memory; a record keeps none), so a page that
        asks for the job it shows never reads another job's output."""
        JOB_TYPES[job_type]
        with self._lock:
            job = self._last.get(job_type)
        if job_id is not None and (job is None or job.job_id != job_id):
            return {"job_type": job_type, "job_id": job_id, "lines": [],
                    "error": f"The output of job {job_id} is not kept: only the latest "
                             f"{JOB_TYPES[job_type].noun.lower()}'s output is kept, while this "
                             "service runs."}
        if job is None:
            return {"job_type": job_type, "job_id": None, "lines": []}
        return {"job_type": job_type, "job_id": job.job_id, "lines": job.tail()}

    def _read_progress_file(self, log_dir: Path | None) -> dict[str, Any] | None:
        """The run's progress reading (`MetricsLogger`'s ``progress.json`` in
        `log_dir`, the logs of the run a status read took), or None when it is
        absent or not one whole JSON object (read half-written)."""
        if log_dir is None:
            return None
        progress_file = log_dir / "progress.json"
        if not progress_file.exists():
            return None
        try:
            with open(progress_file) as f:
                reading = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
        return reading if isinstance(reading, dict) else None

    def get_status(self) -> Dict[str, Any]:
        """Get current training status snapshot, with the GPU slot (`gpu`):
        a test run holding it shows there, never as training.

        **One job per query** (BACKLOG 117, D5): the job, its own run
        directory and request (`_Job.run_dir`, `_Job.config`: a job whose
        process could not start has no run directory, never the run of the job
        before it) and the Fine-tune start are taken once, under the lock; the
        progress reading, the metrics history and the end's snapshot are then
        read from that run directory, outside the lock (never while holding it
        for a checkpoint), so a job started meanwhile never lends this answer
        its files.

        **While the job's process runs** (running, or stopping) the epoch in
        progress (`current_epoch`, counted from 1: the reading's 0-based epoch
        + 1, the one conversion), its `batch`, `total_batches`, `phase` and
        the run's target (`total_epochs`) come from one valid progress reading
        of this job: the file's, else the last one this service read of the
        same job and run directory, kept only while that job is the latest and
        replaced only by one no earlier in the run (its phase, epoch and batch,
        never the host's clock, N5) (a file missing
        or read half-written is not a restart, D4); with none
        yet, no epoch (the job is starting). The
        history's last entry is `latest_metrics`; `completed_epochs` is how
        many epochs it records completed (the WebUI's progress bar counts
        completed work, D2), never the epoch in progress (it read one short,
        the GB10 report of 2026-12-17).

        **Once it ended** (D3) `current_epoch` is the epochs the run completed,
        by its metrics history, else its own ``last.pt``'s record, else None:
        a best or top-k file left without ``last.pt`` is where the run stood
        when it was saved, so it is the `outcome` only, named as that file's
        (S7-R1); no batch, total of batches or phase is said: the trainer
        writes the reading "completed" in its cleanup after a stop or a failure
        too.
        """
        with self._lock:
            job = self._last.get("training")
            result = self._job_fields(job)
            result["config"] = job.config if job is not None else None
            config = result["config"] or {}
            run_dir = job.run_dir if job is not None else None
            result["run_dir"] = str(run_dir) if run_dir is not None else None
            # The Fine-tune start this job is a child of, never another's.
            sequence = self._finetune
            result["finetune"] = (sequence.describe() if sequence is not None and job is not None
                                  and any(child is job.child for child in sequence.children)
                                  else None)
            kept = self._progress_kept
        result["gpu"] = self.gpu_state()
        if run_dir is None:
            return result
        from src.utils.checkpoint_paths import run_checkpoint_dir, run_log_dir

        log_dir = run_log_dir(run_dir)
        metrics = self._read_latest_metrics(run_dir)
        if metrics:
            result["latest_metrics"] = metrics
        done = metrics.get("epoch") if metrics else None
        done = done + 1 if _count(done) else None

        if result["status"] in BUSY_STATUSES:
            result["current_epoch"] = None
            key = (result["job_id"], str(run_dir))
            progress = self._read_progress_file(log_dir)
            if progress is not None:
                with self._lock:
                    # Kept while this job is the latest: a query that took an
                    # older job never replaces the newer job's reading, nor a
                    # query's older reading of this job a newer one (N2).
                    held = self._progress_kept
                    if self._last.get("training") is job and not (
                            held is not None and held[0] == key
                            and _written_before(progress, held[1])):
                        self._progress_kept = (key, progress)
            elif kept is not None and kept[0] == key:
                progress = kept[1]
            if progress is not None:
                epoch = progress.get("epoch")
                result["phase"] = progress.get("phase")
                result["batch"] = progress.get("batch")
                result["total_batches"] = progress.get("total_batches")
                result["current_epoch"] = epoch + 1 if _count(epoch) else None
                # The run's own count (its active stage's end), which an
                # inherited or extended run does not carry in the request.
                result["total_epochs"] = progress.get("total_epochs") or config.get("num_epochs")
            result["completed_epochs"] = done
            return result

        # How the run stands, from its last snapshot's own record, once the
        # process is not running: finished, paused, stopped early, or where it
        # can be continued from (contract M3a).
        if result["status"] in ("stopped", "completed", "failed"):
            snapshot = self.latest_snapshot(run_dir)
            result["outcome"] = snapshot
            recorded = (snapshot or {}).get("completed_epochs")
            # The count is the run's own last save's: another file it kept (a best or
            # top-k save, `latest_saved`'s fallback when last.pt is gone) says where the
            # run stood when that file was saved, and the outcome names it as that file's
            # (Codex's review of 768e217f, S7-R1).
            if done is None and (snapshot or {}).get("readable") and _count(recorded) \
                    and Path(snapshot["checkpoint"]) == run_checkpoint_dir(run_dir) / "last.pt":
                done = recorded
        result["current_epoch"] = result["completed_epochs"] = done
        progress = self._read_progress_file(log_dir)
        result["total_epochs"] = (progress or {}).get("total_epochs") or config.get("num_epochs")
        return result

    def get_metrics_history(self, run_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        Read full metrics history from MetricsLogger JSON logs.

        Args:
            run_dir: the run whose log is read (M5-2: the Training page's run
                view, a run the server lists); the run started last when None.

        Returns:
            Dict with 'train' and 'validation' metric lists.
        """
        log_file = self.metrics_log_file(run_dir)
        if log_file is None:
            return {"train": [], "validation": []}

        try:
            with open(log_file) as f:
                data = json.load(f)
            return {
                "train": data.get("train", []),
                "validation": data.get("validation", []),
            }
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to read metrics log: {e}")
            return {"train": [], "validation": []}

    def _read_latest_metrics(self, run_dir: Path) -> dict[str, Any] | None:
        """The last entry of `run_dir`'s metrics history (its last completed
        epoch, 0-based as logged), or None: none yet, or the file read
        half-written."""
        log_file = self.metrics_log_file(run_dir)
        if log_file is None:
            return None

        try:
            with open(log_file) as f:
                data = json.load(f)
            train_history = data.get("train", []) if isinstance(data, dict) else None
            if train_history and isinstance(train_history[-1], dict):
                return train_history[-1]
        except (json.JSONDecodeError, OSError):
            pass
        return None

    def metrics_log_file(self, run_dir: Optional[Path] = None) -> Optional[Path]:
        """The most recently modified training log file of `run_dir` (the run
        started last when None), or None. Lists the run's ``logs/`` only."""
        from src.utils.checkpoint_paths import run_log_dir

        log_dir = run_log_dir(run_dir) if run_dir is not None else self.log_dir
        if log_dir is None or not log_dir.exists():
            return None

        log_files = sorted(
            log_dir.glob("train_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return log_files[0] if log_files else None

    def latest_snapshot(self, run_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        """The run's latest saved state (`checkpoint_paths.latest_saved`: its
        `last.pt`, else the newest file it kept, a `best.pt` say) as its own
        record describes it, or `None` when the run kept none. The run is
        `run_dir` when given (a stopped job's own), else the run started last.

        Read whole with the safe loader, so only when asked (the stop
        confirmation, a status after the process ended) and cached by the
        file's size and modification time.

        **What it shows of the file is checked as the listing checks it**
        (`checkpoint_paths.text_problem`, `whole_number_problem`,
        `refusal_line`): a lone surrogate in the end, the stop reason or the
        loader's message failed the stop's and every later status's encoding,
        a tensor for an epoch count their serialisation, and a start epoch of
        "x" the read itself. Such a file is shown as not readable, the reason
        naming the field, or, for a read refused, the exception's kind only
        (the loader's text in the service log; LR-S 三).
        """
        from src.utils.checkpoint_paths import (
            latest_saved,
            refusal_line,
            text_problem,
            whole_number_problem,
        )

        run_dir = run_dir if run_dir is not None else self.run_dir
        if run_dir is None:
            return None
        last = latest_saved(run_dir)
        if last is None:
            return None
        try:
            stat = last.stat()
        except OSError:
            return None
        key = (str(last), stat.st_mtime_ns, stat.st_size)
        if self._snapshot_cache and self._snapshot_cache[0] == key:
            return self._snapshot_cache[1]
        try:
            from src.utils.checkpoint_io import read_checkpoint

            read = read_checkpoint(last, map_location="cpu", weights_only=True)
        except Exception as exc:  # noqa: BLE001 - shown, not raised
            # Its kind as the reference, the loader's text in the service log (LR-S 三).
            logger.warning("The run's latest checkpoint %s could not be read", last, exc_info=True)
            snapshot = {"checkpoint": str(last), "readable": False, "reason": refusal_line(exc)}
        else:
            record = read.checkpoint
            # The model fingerprint: the SHA-256 of the bytes this one read
            # parsed (R-41: the run view's details named the file by path only).
            digest = read.identity.sha256
            progress = record.get("progress") if isinstance(record, dict) else None
            progress = progress if isinstance(progress, dict) else {}
            stage = progress.get("stage") if isinstance(progress.get("stage"), dict) else {}
            end = progress.get("end")
            unshown = next((f"its progress.{name} {why}" for name, value, check in (
                ("completed_epochs", progress.get("completed_epochs"), whole_number_problem),
                ("end", end, text_problem),
                ("stop_reason", progress.get("stop_reason"), text_problem),
                ("stage.start_epoch", stage.get("start_epoch"), whole_number_problem),
                ("stage.target_epochs", stage.get("target_epochs"), whole_number_problem))
                if value is not None and (why := check(value)) is not None), None)
            if unshown is not None:
                snapshot = {"checkpoint": str(last), "readable": False, "sha256": digest,
                            "reason": f"{unshown}, so its training state is not shown"}
            else:
                snapshot = {
                    "checkpoint": str(last),
                    "sha256": digest,
                    "readable": True,
                    # The dataset the run trained on, as the checkpoint records it
                    # (M5-2: the Training page's run view, for operators).
                    "dataset_fingerprint": _recorded_dataset(record),
                    "completed_epochs": progress.get("completed_epochs"),
                    "target_epochs": ((stage.get("start_epoch") or 0)
                                      + (stage.get("target_epochs") or 0)) if stage else None,
                    "end": end,
                    "stop_reason": progress.get("stop_reason"),
                    "resumable": (isinstance(record, dict)
                                  and record.get("checkpoint_kind") == "training_state"
                                  and end in (None, "paused")),
                }
        self._snapshot_cache = (key, snapshot)
        return snapshot

    def _read_parent(self, parent_path: str, expected_sha256: Optional[str], whose: str
                     ) -> Tuple[Optional[Any], Optional[Any], Dict[str, Any]]:
        """**The one read of a parent a preview makes** (`preview_continuation`,
        `preview_branch`; ops-wiring round, decision B2): ``(read, record,
        facts)``, the checkpoint as read, its model record and what the
        previews state of it, or ``(None, None, refusal)``.

        `expected_sha256` is the parent's SHA-256 a caller showed: **the one
        place a caller's digest of the parent is compared** (root-cause round,
        P22-S1), by the read itself before the file is loaded
        (`read_checkpoint(expected_sha256=)`); other bytes, or none, are
        refused as changed (``changed: True``). The record is read by the one
        reader, as the training process reads it (`read_model_record`), so a
        file that is no record of this build is refused in its words, after
        `whose` ("The parent", "The branch parent"), the training process's
        name for the role."""
        from src.models.bundle.record import ModelRecordError, has_model_spec, read_model_record
        from src.utils.checkpoint_io import CheckpointChanged, read_checkpoint
        from src.utils.checkpoint_paths import refusal_line

        if expected_sha256 is not None and not (
                isinstance(expected_sha256, str) and _SHA256.fullmatch(expected_sha256)):
            return None, None, {
                "ok": False, "reason": "The parent's model fingerprint sent is not a full "
                                       "SHA-256 hexdigest, so the checkpoint cannot be checked."}
        path = Path(parent_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if expected_sha256 is None and not path.is_file():
            return None, None, {"ok": False, "parent": str(path),
                                "reason": f"{path} does not exist."}
        try:
            read = read_checkpoint(path, map_location="cpu", weights_only=True,
                                   expected_sha256=expected_sha256)
        except CheckpointChanged as exc:
            now = (f"It holds {exc.found[:12]}... now" if exc.found is not None
                   else "It is gone")
            return None, None, {"ok": False, "changed": True, "parent": str(path),
                                "reason": f"The checkpoint changed since it was chosen. {now} "
                                          f"(chosen: {exc.expected[:12]}...)."}
        except Exception as exc:  # noqa: BLE001 - a refusal to show
            # Its kind as the reference, the loader's text in the service log (LR-S 三).
            logger.warning("%s %s could not be read", whose, path, exc_info=True)
            return None, None, {"ok": False, "parent": str(path),
                                "reason": f"{path.name}: {refusal_line(exc)}."}
        record = read.checkpoint if isinstance(read.checkpoint, dict) else {}
        progress = record.get("progress") or {}
        stage = progress.get("stage") or {}
        facts = {
            "parent": str(path),
            "sha256": read.identity.sha256,
            "end": progress.get("end"),
            "completed_epochs": progress.get("completed_epochs"),
            "target_epochs": (int(stage.get("start_epoch", 0))
                              + int(stage.get("target_epochs", 0))) if stage else None,
            # Where a run from it is filed: its model spec's encoder kind (the
            # run layout's key); None for a parent without a spec, which no run
            # continues or branches.
            "architecture": (((record.get("model_spec") or {}).get("encoder") or {}).get("kind")
                             if has_model_spec(record) else None),
            # The dataset the parent trained on, as it records it (M5-2: the
            # Continue drawer compares it with the workspace's current one).
            "dataset_fingerprint": _recorded_dataset(record),
            # A model bundle parent's learning stage and task, from its record
            # (None for a parent without a spec): the run is of that stage.
            "learning_stage": record.get("learning_stage") if has_model_spec(record) else None,
            "task": record.get("task") if has_model_spec(record) else None,
            # The parameter groups whose rate ended at 0, from this read
            # (`run_plan.zero_rate_groups`): the groups an extension's
            # extend_lr replaces, and must be given for; None when the
            # parent records no optimizer rates or they cannot be read.
            "zero_rate_groups": _zero_rate_groups(record),
        }
        # **The parent's record first, by the one reader**, as the training
        # process reads it (`train_model.train`: `read_model_record`, then the
        # plan), so the two refuse a file that is no record of this build in
        # the same words (checkpoint A).
        try:
            model_record = read_model_record(read.checkpoint)
        except ModelRecordError as exc:
            return None, None, {**facts, "ok": False, "reason": f"{whose} {path.name}: {exc}"}
        return read, model_record, facts

    @staticmethod
    def _plan_request(record: Mapping[str, Any], explicit: Mapping[str, Any],
                      **operational: Any) -> Dict[str, Any]:
        """The request a preview's plan is given, as the training process
        gives its own: every current setting (`training_fields.names()`, the
        run's TrainConfig fields), the request's own over the parent's, and
        `operational`. Only the request's fields count as set explicitly, so
        every other learning setting shows as inherited. A setting the parent
        records and this build does not have is not in it, so not inherited;
        a current one the parent does not record is in it with nothing behind
        it, and the plan reads the parent through the one settings decode
        (`run_plan.decode_learning_settings`), as the process does: a rules-1
        parent's freeze is decoded, any other missing setting refused, as the
        process refuses it."""
        from src.config.training_fields import names as setting_names

        recorded = (record.get("config") or {}).get("requested")
        recorded = recorded if isinstance(recorded, dict) else {}
        return {**{name: recorded.get(name) for name in setting_names()}, **explicit,
                "run_dir": "", "pause_after_epoch": None, **operational}

    def preview_continuation(
        self,
        parent_path: str,
        *,
        device: str = "auto",
        extend_epochs: Optional[int] = None,
        requested: Optional[Dict[str, Any]] = None,
        extend_if_finished: bool = False,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """What starting from `parent_path` would do, for the console to show
        before start (contract M3a-3, M3a-4).

        `expected_sha256` is the parent's SHA-256 a caller showed (the run
        list's or an earlier Check's model fingerprint), compared by the one
        read of a parent a preview makes (`_read_parent`); other bytes, or
        none, are refused as changed (``changed: True``, so a caller can add
        what to do for where it showed the fingerprint: the console's "refresh
        the list" or "check it again").

        `requested` is a training request's own fields, set explicitly: a
        stage or task other than the parent's, a setting the parent's stage
        and task do not read or a value its field spec does not take (said
        with ``invalid_settings: True``), and a learning setting that differs
        from the parent's are refused here, as the training process would
        refuse them (`plan_continuation`).

        **The device first**, by the rule the training process and every
        start resolve it by (`_training_device`): a device this host cannot
        give (`auto` without CUDA) is refused in the process's sentence
        before the parent is read, so the console's Check says what Start
        would, and the plan judges the run on the device it would have.

        `extend_if_finished` is the console's: its Extra epochs field belongs to
        a finished parent, and its Extra-epoch rate (`extend_lr`) to a
        finished parent with a parameter group whose rate ended at 0 (this
        read's ``zero_rate_groups``, the groups the rate replaces), so for any
        other parent the value is not sent (`training_console._preview_for`):
        a value left in a field the parent does not take is not a request.
        Every other caller leaves it off, and an `extend_epochs` given for an
        unfinished parent, or an `extend_lr` for a parent with no rate at 0, is
        refused.

        **The same decision the training process makes**
        (`src.utils.run_plan.plan_continuation`), on the parent's own
        record read with the safe loader. A preview is not the check: the
        training process reads the parent again, checks it against the
        workspace's data and graph (M2.3) and decides again on those bytes;
        `start_training` binds it to this preview's read.
        """
        from src.models.bundle.record import MODEL_RECORD_VERSION
        from src.utils.run_plan import RunPlanRefused, SettingsRefused, plan_continuation

        effective_device, refusal = _training_device(device)
        if refusal:
            return {"ok": False, "reason": refusal}
        read, _record, facts = self._read_parent(parent_path, expected_sha256, "The parent")
        if read is None:
            return facts
        path = Path(facts["parent"])
        record = read.checkpoint
        explicit = dict(requested or {})
        if extend_if_finished and facts["end"] != "finished":
            extend_epochs = None
        if extend_if_finished and not (facts["end"] == "finished" and facts["zero_rate_groups"]):
            explicit.pop("extend_lr", None)
        request = self._plan_request(record, explicit, resume_from=str(path),
                                     extend_epochs=extend_epochs,
                                     extend_lr=explicit.get("extend_lr"), device=device)
        try:
            plan = plan_continuation(record, path, request, set(explicit),
                                     device=effective_device,
                                     parent_sha256=read.identity.sha256,
                                     record_version=MODEL_RECORD_VERSION)
        except RunPlanRefused as exc:
            return {**facts, "ok": False, "reason": str(exc),
                    **({"invalid_settings": True} if isinstance(exc, SettingsRefused) else {})}
        return {**facts, "ok": True, "mode": plan.mode, "action": plan.action,
                "inherited": plan.inherited, "decoded": plan.decoded,
                "start_epoch": plan.start_epoch, "end_epoch": plan.end_epoch,
                "stage": plan.stage}

    def preview_branch(
        self,
        parent_path: str,
        *,
        device: str = "auto",
        requested: Optional[Dict[str, Any]] = None,
        expected_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """What branching `parent_path` would do (contract §9.2, BACKLOG 23;
        ops-wiring round, decisions B1, B2): a new run of the parent's stage
        and task from its weights, with a new optimizer and schedule, its
        settings the parent's but those `requested` changes. For a page to
        show before start, and the decision `start_training` starts a branch
        by.

        The parent is read once, as a continuation's is (`_read_parent`,
        where `expected_sha256` is compared), then the request is judged by
        the functions the training process judges it by, in the order the
        process judges a branch this runner starts (its stage and task the
        parent's), so a request with one refusal is refused in the process's
        words: two parents named (`parents_problem`); the device, by the rule
        the process and every start resolve it by (`_training_device`), before
        the parent is read, the plan then judging the run on it; a stated
        stage or task other than the parent's, then a parent without weights
        (`branch_parent_problem`, whose stage and task check is the plans'
        one, `run_plan.parent_identity_problem`; a request that states
        neither branches the parent's); **the plan** (`run_plan.plan_branch`:
        the record and rules, a setting the parent's stage and task do not
        read and each stated value by its field spec, `stated_problem`, a
        weights-only parent, an extension, a setting off the list, the rules
        across settings, mixed precision); and the hop list against the
        parent's encoder (`hops_problem`). The process makes them in that
        order once it has read its parent, and checks the parent's data
        against the workspace's before its plan, which a preview does not
        read. A refusal of the request's settings themselves (a setting not
        read or off the list, a value, a rule, the hop list) says
        ``invalid_settings: True``.

        Returns the parent's facts and, when it can be branched, ``mode``
        "branch", the plan's ``action``, the ``inherited`` and ``decoded``
        settings, the ``changes`` (``{}`` for a same-settings branch) and
        ``changeable``, the closed list of settings a branch of its stage and
        task may change (`recipe.branch_settings`), so a page offers the list
        the plan judges by and never holds one of its own. A preview is not
        the check: `start_training` binds the training process to this
        read's digest (`--expect-parent-sha256`), and the process reads the
        parent again and checks it against the workspace's data and split
        before it plans again.
        """
        from src.config.recipe import branch_settings
        from src.models.bundle.record import MODEL_RECORD_VERSION, branch_parent_problem
        from src.models.bundle.spec import hops_problem
        from src.utils.run_plan import RunPlanRefused, SettingsRefused, parents_problem, plan_branch

        explicit = dict(requested or {})
        problem = parents_problem({**explicit, "branch_from": parent_path})
        if problem:
            return {"ok": False, "invalid_settings": True, "reason": problem}
        effective_device, refusal = _training_device(device)
        if refusal:
            return {"ok": False, "reason": refusal}
        read, model_record, facts = self._read_parent(parent_path, expected_sha256,
                                                      "The branch parent")
        if read is None:
            return facts
        path = Path(facts["parent"])
        record = read.checkpoint
        stage, task = model_record.learning_stage, model_record.task
        told = (explicit.get("learning_stage", stage), explicit.get("task", task))
        problem = branch_parent_problem(model_record, record, *told, path.name)
        if problem:
            return {**facts, "ok": False, "reason": problem}
        request = self._plan_request(record, explicit, branch_from=str(path),
                                     extend_epochs=explicit.get("extend_epochs"),
                                     extend_lr=explicit.get("extend_lr"), device=device)
        try:
            plan = plan_branch(record, path, request, set(explicit), device=effective_device,
                               record_version=MODEL_RECORD_VERSION)
        except RunPlanRefused as exc:
            return {**facts, "ok": False, "reason": str(exc),
                    **({"invalid_settings": True} if isinstance(exc, SettingsRefused) else {})}
        problem = hops_problem(plan.settings.get("num_neighbors"),
                               model_record.model_spec.encoder)
        if problem:
            return {**facts, "ok": False, "invalid_settings": True, "reason": problem}
        return {**facts, "ok": True, "mode": "branch", "action": plan.action,
                "inherited": plan.inherited, "decoded": plan.decoded, "changes": plan.changes,
                "changeable": sorted(branch_settings(stage, task))}

    # =========================================================================
    # Checkpoint Management
    # =========================================================================

    def get_checkpoints(
        self, data_dir: Optional[str] = None, conv_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List a workspace's run checkpoints with metadata (contract M3a-2).

        Every run's, or those of the one directory under ``runs/`` named
        `conv_type`, through the shared listing, each file read once
        (`checkpoint_paths.read_run_checkpoints`, M5-1) **within the
        workspace**, as the server's list reads it: a file that resolves
        outside it is listed with that reason and never opened. Runs most
        recently trained first, newest file first within a run. The workspace
        defaults to the last training request's. What each file is comes from
        its own record; a listed file is not thereby verified, and a file
        outside the run layout is reached by its path.

        Each entry carries the SHA-256 of the bytes read (`sha256`), the
        Trainer's validation figure (`validation`: metric and value, or None),
        the dataset fingerprint it records (`dataset_fingerprint`) and, for a
        file the read refused, why (`metadata_problem`), beside the keys the
        console and the route already read.

        Returns:
            List of checkpoint info dicts.
        """
        from src.models.bundle.record import listed_record
        from src.utils.checkpoint_paths import read_run_checkpoints, shown_path

        if data_dir is None:
            if not self._config:
                return []
            data_dir = self._config.get("data_dir", "")
        if workspace_problem(data_dir):  # nothing named: nothing listed, none assumed
            return []
        workspace = self.workspace_path(data_dir)

        checkpoints = []
        for entry in read_run_checkpoints(workspace, conv_type, within=workspace):
            try:
                stat: Optional[os.stat_result] = entry.path.stat()
            except OSError:
                if entry.path != entry.run_dir:
                    continue  # removed since it was listed: there is nothing to show
                # A directory the listing could not list (one it may not
                # enter): listed with its reason, and no size or time.
                stat = None
            # Text as every answer shows it, and the identity apart from it.
            architecture, run_name, filename = entry.names
            info: Dict[str, Any] = {
                "filename": filename,
                "filepath": shown_path(entry.path),
                "size_mb": round(stat.st_size / (1024 * 1024), 2) if stat is not None else 0.0,
                "modified": (datetime.fromtimestamp(stat.st_mtime).isoformat()
                             if stat is not None else ""),
                "run": run_name,
                "run_dir": shown_path(entry.run_dir),
                "architecture": architecture,
                "key": entry.key,
                "run_key": entry.run_key,
                "sha256": entry.sha256,
                "validation": ({"metric": entry.validation[0], "value": entry.validation[1]}
                               if entry.validation else None),
                "dataset_fingerprint": entry.dataset_fingerprint,
                "metadata_problem": entry.problem,
            }
            # The file's own record, from the same read as the digest; a file
            # the read refused has none.
            if entry.logs is not None:
                info["epoch"] = entry.epoch
                info["metrics"] = entry.logs
                info["checkpoint_kind"] = entry.checkpoint_kind
                # The model record's summary, by the one reader of records.
                info.update(listed_record(entry.model_record))

            checkpoints.append(info)

        return checkpoints

    # =========================================================================
    # System Resource Monitoring
    # =========================================================================

    @staticmethod
    def get_system_resources() -> Dict[str, Any]:
        """
        Get GPU and RAM resource utilization.

        Uses nvidia-smi subprocess for GPU stats (avoids importing torch in webui).
        Uses /proc/meminfo or psutil for RAM.

        Returns:
            Dict with gpu and ram fields.
        """
        gpu_info = TrainingManager._get_gpu_info()
        ram_info = TrainingManager._get_ram_info()
        resources: Dict[str, Any] = {
            "gpu": gpu_info,
            "ram": ram_info,
            "unified_memory": TrainingManager._detect_unified_memory(gpu_info, ram_info),
            "timestamp": datetime.now().isoformat(),
        }
        return resources

    # Truly integrated SoCs where the GPU and CPU share ONE physical pool and
    # nvidia-smi (and NVML) report GPU memory as [N/A] / NOT_SUPPORTED, so there
    # is no separate VRAM figure to show. Matched case-insensitively vs GPU name.
    # NOTE: Grace Hopper (GH200) and Grace-Blackwell superchips (GB200/GB300) are
    # deliberately EXCLUDED — they have discrete HBM that nvidia-smi reports
    # correctly, so their VRAM bar is meaningful and must stay visible.
    _UNIFIED_GPU_TAGS = ("GB10", "JETSON", "ORIN", "XAVIER", "THOR", "TEGRA")

    @staticmethod
    def _detect_unified_memory(gpu_info: Dict[str, Any], ram_info: Dict[str, Any]) -> bool:
        """Detect a unified-memory architecture (e.g. DGX Spark GB10, Grace Hopper).

        Two independent signals, either is sufficient:
          1. GPU name matches a known integrated/unified SoC.
          2. GPU-visible memory is about as large as total system RAM — physically
             only possible when they are the same shared pool (a discrete GPU's
             VRAM is far smaller than system RAM).
        torch is intentionally not imported here (webui avoids the torch dep).
        """
        devices = gpu_info.get("devices", [])
        if not gpu_info.get("available") or not devices:
            return False

        # Signal 1: known integrated SoC by name.
        for dev in devices:
            name = str(dev.get("name", "")).upper()
            if any(tag in name for tag in TrainingManager._UNIFIED_GPU_TAGS):
                return True

        # Signal 2: GPU memory ~= system RAM (shared pool). Conservative ratio so
        # high-VRAM discrete cards on small-RAM hosts don't false-positive.
        ram_total_mb = float(ram_info.get("total_gb", 0) or 0) * 1024.0
        gpu_total_mb = max((float(d.get("memory_total_mb", 0) or 0) for d in devices), default=0.0)
        if ram_total_mb > 0 and gpu_total_mb > 0:
            if gpu_total_mb / ram_total_mb >= 0.85:
                return True

        return False

    @staticmethod
    def _get_gpu_info() -> Dict[str, Any]:
        """Query GPU info via nvidia-smi."""
        gpu_info: Dict[str, Any] = {
            "available": False,
            "devices": [],
        }

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode == 0:
                gpu_info["available"] = True
                for line in result.stdout.strip().split("\n"):
                    if not line.strip():
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 6:
                        # nvidia-smi prints "[N/A]" / "[Not Supported]" for fields a
                        # driver can't read — integrated GPUs like the GB10 return
                        # [N/A] for memory. Parse numerics defensively (-> None) so a
                        # placeholder doesn't crash the whole resource poll; the
                        # frontend renders "N/A" for missing values.
                        try:
                            index = int(parts[0])
                        except ValueError:
                            continue
                        gpu_info["devices"].append(
                            {
                                "index": index,
                                "name": parts[1],
                                "utilization_percent": TrainingManager._safe_float(parts[2]),
                                "memory_used_mb": TrainingManager._safe_float(parts[3]),
                                "memory_total_mb": TrainingManager._safe_float(parts[4]),
                                "temperature_c": TrainingManager._safe_float(parts[5]),
                            }
                        )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass

        return gpu_info

    @staticmethod
    def _safe_float(value: str) -> Optional[float]:
        """Parse an nvidia-smi numeric field, returning None for non-numeric
        placeholders like '[N/A]' or '[Not Supported]' (seen on integrated GPUs)."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _get_ram_info() -> Dict[str, Any]:
        """Get RAM usage info."""
        ram_info: Dict[str, Any] = {}

        try:
            import psutil

            mem = psutil.virtual_memory()
            ram_info = {
                "total_gb": round(mem.total / (1024**3), 2),
                "used_gb": round(mem.used / (1024**3), 2),
                "available_gb": round(mem.available / (1024**3), 2),
                "percent": mem.percent,
            }
        except ImportError:
            # Fallback 1: read /proc/meminfo on Linux
            try:
                meminfo: Dict[str, float] = {}
                with open("/proc/meminfo") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 2:
                            key = parts[0].rstrip(":")
                            value_kb = float(parts[1])
                            meminfo[key] = value_kb

                total = meminfo.get("MemTotal", 0) / (1024 * 1024)
                available = meminfo.get("MemAvailable", 0) / (1024 * 1024)
                ram_info = {
                    "total_gb": round(total, 2),
                    "used_gb": round(total - available, 2),
                    "available_gb": round(available, 2),
                    "percent": round((total - available) / total * 100, 1) if total > 0 else 0,
                }
            except OSError:
                # Fallback 2: Windows via ctypes kernel32
                try:
                    import ctypes

                    class MEMORYSTATUSEX(ctypes.Structure):
                        _fields_ = [
                            ("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                        ]

                    mem_status = MEMORYSTATUSEX()
                    mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status))  # type: ignore[attr-defined]

                    total_gb = mem_status.ullTotalPhys / (1024**3)
                    avail_gb = mem_status.ullAvailPhys / (1024**3)
                    used_gb = total_gb - avail_gb
                    ram_info = {
                        "total_gb": round(total_gb, 2),
                        "used_gb": round(used_gb, 2),
                        "available_gb": round(avail_gb, 2),
                        "percent": round(used_gb / total_gb * 100, 1) if total_gb > 0 else 0,
                    }
                except (OSError, AttributeError, ValueError):
                    ram_info = {"error": "Unable to read memory info"}

        return ram_info


# Module-level singleton instance
training_manager = TrainingManager()


def start_from_one_reading(start: Callable[[], T],
                           environ: Optional[Mapping[str, str]] = None) -> T:
    """**A job's start, resolved from one reading of the saved settings**
    (INTERFACE_SPEC §2.1's snapshot rule; the review of `88bbccd`, DS-R2,
    2026-12-01). `start` is the caller's whole start: it resolves every
    folder, URL and path the job takes, through whichever readers it needs,
    and calls this runner's start. It runs while one reading is held
    (`deployment_settings.one_reading`), so every reader it calls reads that
    reading, and the runner's start compares the reading with the file under
    its lock (`_slot_refusal_locked`), the lock every Apply writes under
    (`run_with_slots`). So an Apply either came first, and the start is
    refused (`SETTINGS_APPLIED_MEANWHILE`) and run again from a new reading,
    or comes once the job holds its slot, and waits for it as its key's gates
    say: a job never mixes two generations of the settings, records what it
    runs, and never takes a value an Apply answered as replaced. At most
    `READING_ATTEMPTS` readings; returns what the last `start` returned (its
    refusal, if every reading was replaced before its start). `environ` names
    the settings file as the readers `start` calls are given it (the
    process's when None)."""
    result = None
    for _ in range(READING_ATTEMPTS):
        with deployment_settings.one_reading(environ) as held:
            result = start()
        if not held.superseded:
            break
    return result


__all__ = [
    "DATA",
    "GPU",
    "JOB_TYPES",
    "JobType",
    "READING_ATTEMPTS",
    "SETTINGS_APPLIED_MEANWHILE",
    "TrainingManager",
    "is_unexpected_output_line",
    "job_records_directory",
    "start_from_one_reading",
    "training_manager",
]
