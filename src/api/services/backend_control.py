"""
SHEPHERD-Advanced Backend Control Service
=========================================
Self-restart for the backend process, driven by the Runtime Settings tab.

Module: src/api/services/backend_control.py
Absolute Path: /home/user/SHEPHERD-Advanced/src/api/services/backend_control.py

Purpose:
    The backend runs as a single ``python -m uvicorn src.api.main:app`` process
    that serves BOTH the REST API and the Gradio UI (mounted at /ui). Some
    Runtime Settings (notably the CUDA memory allocator) are read once at
    process startup, so applying a new value requires relaunching that process.
    This service provides an in-process restart by re-exec'ing the interpreter
    with the same arguments (``os.execve``), which keeps the same PID and parent
    -- on POSIX, where the launcher exec'd into the server, whoever started it
    (a terminal, the service manager); on Windows the launcher waiting on it --
    while giving CUDA a fresh start under the newly chosen allocator.

Safety:
    A restart is REFUSED while any job of the job runner runs, in either slot
    (a GPU job: training or a test run; a data job: a source download or a
    workspace build), or while a model load or a stop of inference runs — the
    UI also greys the button out for a job, but this server-side guard is the
    real safety net. The refusal names the job that runs (`_job_busy_words`).
    After its delay the restart closes the job runner's slots only if every
    one is still idle and they are open, in one step (`close_if_idle`), and
    keeps them closed through the exec, so no job can start in between. **Then
    it stops serving** through the one stop (`AppState.stop_serving`, I7): the
    accepted diagnoses finish and the model and its GPU lock are given back
    before the image is replaced. A model loaded from the page is not loaded
    again; one the environment configures for start-up loads again through
    the new process's lifecycle; a failed exec loads nothing. The
    final check that the backend has not begun to stop and the exec are one
    step under the runner's lock (`exec_if_closed_for_restart`), and a stop
    signal is recorded by its handler before anything else, so a backend
    that began to stop is not restarted; only a stop signal that arrives as
    the exec is made, before its handler has recorded it, is lost with the
    old process image. That is a limit of this self-exec design, not of
    every restart: a restart made by a supervisor could close it, and none
    is built (BACKLOG 47).

Stop service (UI-06e, 2026-11-16):
    A service started from the desktop entry has no terminal to press Ctrl-C
    in, so Settings offers "Stop service" beside Restart Backend
    (`stop_backend`). It is refused while any job runs or a model load or a
    stop of inference runs, like a restart, and after its delay it closes the
    job runner's slots only if they are still idle and open (`close_if_idle`,
    one step, so no job starts in between) and then sends this process the
    SIGTERM a service manager sends: the backend's one orderly stop
    (`src.api.main`'s shutdown signals), which stops serving and gives the
    GPU lock back, and the launcher's instance record is removed. The log
    names what asked for the stop. A failure to send the signal opens the
    slot again, and the process serves on.

Allocator re-resolution:
    The launcher records HOW ``PYTORCH_ALLOC_CONF`` was set via the
    ``SHEPHERD_ALLOC_SOURCE`` env marker. If it came from a preset, we
    re-resolve it from the freshly saved settings on restart so a newly chosen
    allocator actually takes effect; an explicit user override is preserved.

Dependencies:
    - src.api.services.training_manager: the job runner's slots (the restart lock)
    - src.api.main: the service's serving lifecycle (`app_state`), imported
      when a restart is asked for (it is the composition root)
    - src.config.runtime_presets: allocator preset resolution (gradio-free)

Called by:
    - src/webui/components/runtime_settings.py (Restart Backend button + poll;
      Stop service)

Version: 1.0.0
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from typing import Callable, Dict, List, Optional

from src.api.services.training_manager import GPU, training_manager
from src.config.runtime_presets import (
    ALLOC_SOURCE_ENV,
    allocator_env,
    load_runtime_settings,
)

logger = logging.getLogger(__name__)

# ALLOC_SOURCE_ENV, the marker recording where PYTORCH_ALLOC_CONF came from, is
# defined beside the rule that reads it (`src.config.runtime_presets`) and
# re-exported here for the callers that already import it from this module.

def is_training_active(default_on_error: bool = False) -> bool:
    """True while any job of the job runner is running or stopping, in either
    slot: a GPU job (training or a test run) or a data job (a source download,
    a workspace build). Restart and Stop service must be blocked then: a
    re-exec or a stop would orphan its subprocess. The name predates test
    runs (M5) and data jobs; the job runner's slots are what it reads
    (`TrainingManager.running_jobs`).

    ``default_on_error`` is what to return when the status can't be read:
    callers that gate a destructive restart pass ``True`` (fail closed — treat
    an unknown state as "busy"), while the UI polling path keeps the default
    ``False`` (fail open — a transient read error must not break the page).
    """
    try:
        return bool(training_manager.running_jobs())
    except Exception:
        logger.debug("is_training_active: status check failed", exc_info=True)
        return default_on_error


#: How Restart's and Stop service's words name a GPU job (training or a test
#: run), as they always have (`running_job_names`).
GPU_JOB_NAME = "a GPU job (training or a test run)"
#: A refusal's words when the runner cannot be read (a destructive action
#: fails closed: `is_training_active(default_on_error=True)`), and when the
#: job the refusal was decided on has ended since.
_UNREAD_JOB_BUSY = "The job runner could not be read, so a job may be in progress"
_ANY_JOB_BUSY = "A job is in progress"


def running_job_names() -> Optional[List[str]]:
    """**The jobs running now, as Restart and Stop service name them** (§2.7),
    the GPU slot's first: `GPU_JOB_NAME` for the GPU slot's job, the data
    job by its type's noun ("a workspace build") for the data slot's. [] when
    none runs now (the one a refusal was decided on has ended since), None
    when the job runner cannot be read. The one rule both the backend's
    refusals (`_job_busy_words`) and the Settings note beside the buttons
    read."""
    try:
        running = training_manager.running_jobs()
    except Exception:  # noqa: BLE001 - words for a refusal already decided
        logger.debug("The running jobs could not be read for a refusal", exc_info=True)
        return None
    return [GPU_JOB_NAME if job["resource"] == GPU else job["noun"][:1].lower() + job["noun"][1:]
            for job in running]


def _job_busy_words() -> str:
    """**The running job, as Restart's and Stop service's refusals name it**
    (`running_job_names`): "A GPU job (training or a test run) is in
    progress" for the GPU slot's job; the data job by its type's noun ("A
    workspace build is running") for the data slot's; both, joined, when both
    run."""
    names = running_job_names()
    if names is None:
        return _UNREAD_JOB_BUSY
    if not names:
        return _ANY_JOB_BUSY
    said = ", and ".join(f"{name} is in progress" if name == GPU_JOB_NAME else
                         f"{name} is running" for name in names)
    return said[:1].upper() + said[1:]


def resolve_restart_env(env: Dict[str, str]) -> Dict[str, str]:
    """Return a copy of ``env`` with the allocator re-resolved for restart.

    The saved allocator preset is applied when the current allocator is
    "preset-derived":
      - the launcher applied it from a preset (``SHEPHERD_ALLOC_SOURCE ==
        "preset"``), or
      - the backend was launched directly (e.g. bare ``uvicorn``) with **no**
        marker and **no** explicit allocator env var — so applying a setting via
        the UI and restarting actually takes effect.

    An explicit override is preserved untouched:
      - ``SHEPHERD_ALLOC_SOURCE == "env"`` (launcher saw an override at launch), or
      - a ``PYTORCH_ALLOC_CONF`` / ``PYTORCH_CUDA_ALLOC_CONF`` present without a
        marker (set directly by whoever started the process).
    """
    # The rule itself is `allocator_env`, shared with the service entry point, so
    # a restart and a start cannot come to disagree.
    return allocator_env(env, load_runtime_settings())


def build_restart_argv(executable: str, argv: List[str]) -> List[str]:
    """Reconstruct the command to re-exec the current backend process.

    The backend is launched as ``python -m uvicorn src.api.main:app ...`` so
    ``argv[0]`` is uvicorn's ``__main__.py``; rebuild it as an explicit
    ``-m uvicorn`` invocation. For any other entry point, re-run the interpreter
    against the same argv verbatim.
    """
    argv0 = argv[0] if argv else ""
    looks_like_uvicorn = (
        "uvicorn" in os.path.basename(argv0)
        or f"{os.sep}uvicorn{os.sep}" in argv0
    )
    if looks_like_uvicorn:
        return [executable, "-m", "uvicorn", *argv[1:]]
    return [executable, *argv]


def restart_backend(
    delay: float = 1.5,
    _scheduler: Callable[[Callable[[], None]], None] | None = None,
    _execv: Callable[[str, List[str], Dict[str, str]], None] = os.execve,
) -> Dict[str, object]:
    """Restart the backend (uvicorn) process after a short delay.

    Refuses while a GPU job (training or a test run) is in progress, and while
    a model load or a stop of inference runs. The delay lets the triggering HTTP
    response flush to the browser before the process image is replaced; the page
    then reconnects once the fresh backend is up.

    The ``_scheduler`` / ``_execv`` hooks exist for testing — production uses a
    daemon thread and ``os.execve``.
    """
    from src.api.main import app_state

    # Fail closed for this destructive action: an unreadable status blocks it.
    if is_training_active(default_on_error=True):
        return {"success": False, "error": f"{_job_busy_words()} — restart is locked."}
    if app_state.lifecycle_busy():
        return {"success": False,
                "error": "A model is being loaded or inference is stopping — restart is locked."}

    executable = sys.executable
    argv = build_restart_argv(executable, sys.argv)

    def _worker() -> None:
        time.sleep(delay)
        # **The GPU slot is closed before the image is replaced** (root-cause
        # review, P23-1): checked idle and open, and closed, in one step under
        # the job runner's lock, so a job started during the delay (through
        # the REST API or another tab) is seen here and the restart aborted,
        # and one asked for after it is refused at the slot; none is orphaned
        # by the exec. A slot the backend's stop closed during the delay
        # aborts the restart too (T2-V2). **The final check and the exec are
        # one step** (round 3 of the review fixes, P3-3): after the environment
        # is resolved, the exec runs under the runner's lock only while the
        # restart still owns the slot and no stop signal has been recorded (its
        # handler records it first), so a stop that began meanwhile aborts the
        # restart, and one that begins during the exec waits for the lock until
        # the image is gone. Lost, as no check in this self-exec design can
        # prevent (BACKLOG 47): a stop signal whose handler had not recorded it
        # when the final check ran. The slot stays closed through execve,
        # which does not return; only a failed execve opens it again, and only
        # the close this restart made, never a stop's that came meanwhile.
        aborted = ("Backend restart aborted: a job became active, or the backend began to "
                   "stop, before the process was replaced.")
        if not training_manager.close_if_idle():
            logger.warning(aborted)
            return
        # **Serving stops before the exec** (I7): with the slot closed, the
        # accepted diagnoses finish and the model and the GPU lock are given
        # back (the lock's descriptor is close-on-exec too, but the drain and
        # the description are this stop's). A load or a stop begun during the
        # delay aborts the restart and opens the slot again, and so does a
        # stop that fails: the process serves on, and no job is refused for
        # a restart that is not coming.
        from src.api.main import LifecycleBusy, app_state

        try:
            stopped = app_state.stop_serving(by="restart")
            if stopped.released:
                logger.info(stopped.message)
            env = resolve_restart_env(dict(os.environ))
            logger.info("Restarting backend: %s", " ".join(argv))
            if not training_manager.exec_if_closed_for_restart(
                    lambda: _execv(executable, argv, env)):
                logger.warning(aborted)
        except LifecycleBusy as busy:
            logger.warning("Backend restart aborted: %s", busy)
            training_manager.open(closed_by=training_manager.CLOSED_BY_RESTART)
        except Exception:  # noqa: BLE001 — log and leave the process running
            logger.exception("Backend restart failed (its stop of serving, or the execve)")
            training_manager.open(closed_by=training_manager.CLOSED_BY_RESTART)

    scheduler = _scheduler or (
        lambda fn: threading.Thread(
            target=fn, daemon=True, name="backend-restart"
        ).start()
    )
    scheduler(_worker)
    return {"success": True}


def _send_stop_signal() -> None:
    """This process's orderly stop: the SIGTERM a service manager sends,
    which the backend's shutdown signals handle (`src.api.main`). On Windows,
    where a SIGTERM sent by `os.kill` is TerminateProcess and no handler
    runs, it is raised in this process, so the handler uvicorn installed
    runs (not verified on Windows)."""
    if os.name == "nt":  # pragma: no cover - Windows
        signal.raise_signal(signal.SIGTERM)
    else:
        os.kill(os.getpid(), signal.SIGTERM)


#: Why a stop is refused, said beside the button and returned by the backend
#: (while a job runs, the running job's words, `_job_busy_words`).
STOP_BUSY_LIFECYCLE = ("A model is being loaded or inference is stopping — Stop service is "
                       "locked.")


#: Who asked for the stop this process is making (`stop_backend`), set just
#: before its signal is sent, so the signal's own log line says it was this
#: request and not a signal from outside (`stop_asked_by`; FL-SVC). A plain
#: store: the signal handler's side only reads it.
_ASKED_BY: Optional[str] = None


def stop_asked_by() -> Optional[str]:
    """Who asked this process to stop through `stop_backend`, or None (no
    such request: a stop signal came from outside)."""
    return _ASKED_BY


def stop_backend(
    delay: float = 1.0,
    *,
    asked_by: str = "Stop service in Settings",
    _scheduler: Callable[[Callable[[], None]], None] | None = None,
    _signal: Callable[[], None] = _send_stop_signal,
) -> Dict[str, object]:
    """Stop the service (the backend and the dashboard it serves) after a
    short delay, through its orderly stop (module docstring, "Stop service").

    Refused, with nothing scheduled, while any job runs, in either slot (an
    unreadable status counts as one; the refusal names the job,
    `_job_busy_words`), and while a model load or a stop of inference runs.
    The delay lets the answer reach the page first. After it the job runner's
    slot is closed only if it is still idle and open, in one step; a job
    started meanwhile aborts the stop, and the process serves on. Then the
    log names who asked (`asked_by`) and the stop signal is sent. D8's check
    is the caller's, as for a restart.

    The ``_scheduler`` / ``_signal`` hooks exist for testing — production uses
    a daemon thread and a SIGTERM to this process."""
    from src.api.main import app_state

    if is_training_active(default_on_error=True):
        return {"success": False, "error": f"{_job_busy_words()} — Stop service is locked."}
    if app_state.lifecycle_busy():
        return {"success": False, "error": STOP_BUSY_LIFECYCLE}

    def _worker() -> None:
        global _ASKED_BY
        time.sleep(delay)
        if not training_manager.close_if_idle():
            logger.warning("Stop service aborted: a job became active, or the backend began to "
                           "stop or restart, before the stop was sent.")
            return
        logger.warning("Stopping the service (pid %s): asked for by %s.", os.getpid(), asked_by)
        _ASKED_BY = asked_by
        try:
            _signal()
        except Exception:  # noqa: BLE001 — log and leave the process running
            _ASKED_BY = None
            logger.exception("Stop service failed: the stop signal could not be sent")
            training_manager.open(closed_by=training_manager.CLOSED_BY_RESTART)

    scheduler = _scheduler or (
        lambda fn: threading.Thread(target=fn, daemon=True, name="backend-stop").start()
    )
    scheduler(_worker)
    return {"success": True}


__all__ = [
    "ALLOC_SOURCE_ENV",
    "STOP_BUSY_LIFECYCLE",
    "is_training_active",
    "resolve_restart_env",
    "build_restart_argv",
    "restart_backend",
    "stop_backend",
]
