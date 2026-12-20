"""
The job runner (M5): training and test runs, one GPU job at a time.
===================================================================
`training_manager` reshaped in place: one GPU slot that a running **or
stopping** job of either type holds; a stop that never crosses job types; a
test run's command line built from the server's lists and settings only; and,
once a test run has ended, what it left read from the disk, never from its
exit status alone. Processes are `FakeProcess` stand-ins, except where a real
child must hold the GPU lock. The data slot beside it, and the job-id binding of
a stop, are tests/unit/test_job_slots.py (INTERFACE_SPEC §2.7).

Module: tests/unit/test_job_runner.py
"""
from __future__ import annotations

import inspect
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")

import src.api.services.training_manager as tm
from src.api.services.training_manager import TestRunInputs, TrainingManager, build_test_argv
from src.evaluation import protocols
from src.utils.gpu_lock import (
    LOCK_FILE_NAME,
    SERVING_COMMAND,
    SERVING_JOB_TYPE,
    WORKSPACES_ROOT_ENV,
    GpuLock,
    probe,
    take_gpu_lock,
)
from tests.fixtures.capabilities import described
from tests.fixtures.job_processes import FakeProcess

SHA_CKPT = "c" * 64
SHA_VERSION = "e" * 64
#: The listed version's counts (its `cohort.json`'s): a source that lists
#: causal and candidate genes, so no protocol lacks what it needs.
COUNTS = {"source_cases": 3, "ranked_eligible": 3,
          "genes": {"cases_with_causal_genes": 3, "cases_with_candidate_genes": 3}}


@pytest.fixture(autouse=True)
def _device_setting(monkeypatch):
    """Each test uses the lock tests/conftest.py gives it (the one under its
    own workspaces root), or names its own; the developer's environment never
    decides, nor its serving device: the deployment's device is ``cpu``, as a
    development host sets it, so a test run starts on any host (a start
    resolves it first, T08 flow); a test of the device sets its own."""
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")


def _lock_under(monkeypatch, root: Path) -> None:
    """The lock under the workspaces root `root`, its one name (root-cause
    review, P24-S1)."""
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(root))


def _end_real_job(manager: TrainingManager, job_type: str = "training") -> None:
    """A test's own real child, stopped by its pid if it still runs (a test
    that failed), so no process outlives the test."""
    job = manager._last.get(job_type)
    if job is None or job.process is None:
        return
    if job.process.poll() is None:
        job.process.kill()
        job.process.wait(timeout=10)
    job.done.wait(30)


def base_start(workspace: Path, **settings) -> dict:
    """A training start as the runner takes a new run: a base (K8, TM12: a new
    run is a base; a finetune is a Fine-tune start's). The workspace, the
    stage and the CPU, the recipe filling the rest, pass the start's own
    checks of its settings (`_new_bundle_run`) and of its device (the
    training process's resolver, which refuses auto on a host without CUDA,
    decision S4), so each test reaches the slot, the lock or the stop it
    checks."""
    return {"data_dir": str(workspace), "learning_stage": "base", "device": "cpu", **settings}


class Popens:
    """`subprocess.Popen` replaced: each call takes the next fake process."""

    def __init__(self, *processes: FakeProcess) -> None:
        self.queue = list(processes)
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        return self.queue.pop(0)


@pytest.fixture
def popen(monkeypatch):
    holder = {}

    def install(*processes):
        holder["popen"] = Popens(*processes)
        monkeypatch.setattr("subprocess.Popen", holder["popen"])
        return holder["popen"]

    yield install
    for process in holder.get("popen", Popens()).queue:
        process.finish(0)


@pytest.fixture
def inputs(tmp_path):
    registry = tmp_path / "registry"
    registry.mkdir()
    workspace = tmp_path / "workspaces" / "ws"
    return TestRunInputs(
        registry=registry, version_label="mygene2-2026-10", version_sha256=SHA_VERSION,
        workspace=workspace,
        checkpoint=workspace / "runs" / "gatv2" / "r1" / "checkpoints" / "best.pt",
        checkpoint_sha256=SHA_CKPT, protocol="disease", learning_stage="finetune",
        task="disease", capabilities=described("finetune", "disease"),
        version_kind=protocols.SUPPLIED, version_counts=COUNTS)


def reports(inputs: TestRunInputs) -> Path:
    return inputs.registry / "versions" / inputs.version_label / "reports"


def wait_for(predicate, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


def ended(manager: TrainingManager, job_type: str) -> None:
    assert manager._last[job_type].done.wait(5), f"the {job_type} job did not end"


#: The registration's states, by the runner's True / False / None.
KEPT = {True: "kept", False: "not_kept", None: "cannot_be_checked"}
REGISTERED = {True: "registered", False: "not_registered", None: "cannot_be_checked"}


class Reader:
    """A report-state reader with the registration helper's signature
    (`registration.report_state`) that records what it was asked and answers
    a `ReportState`."""

    def __init__(self, kept, registered, why_kept="the reader's kept reason",
                 why_registered="the reader's registered reason"):
        self.answer = (kept, registered, why_kept, why_registered)
        self.asked = []

    def __call__(self, report, *, checkpoint, expected_sha256=None):
        from src.evaluation.registration import ReportState

        self.asked.append((report, checkpoint, expected_sha256))
        kept, registered, why_kept, why_registered = self.answer
        return ReportState(KEPT[kept], why_kept, REGISTERED[registered], why_registered,
                           expected_sha256, None, None)


REPORT_SHA = "a" * 64
RUN_ID = f"20261020T100000Z-{SHA_CKPT[:12]}-0a1b2c3d"


def outcome_path(popens) -> Path:
    """The `--outcome` file the runner passed to the latest test run."""
    argv = popens.calls[-1]
    return Path(argv[argv.index("--outcome") + 1])


def write_outcome(path: Path, inputs: TestRunInputs, *, complete=True,
                  registration=None, report=None) -> Path:
    """What measure_scorer writes there once its report is published."""
    report = report or reports(inputs) / RUN_ID / "report.json"
    path.write_text(json.dumps({
        "schema_version": 1, "complete": complete, "run_id": report.parent.name,
        "report": str(report), "report_sha256": REPORT_SHA,
        "checkpoint": str(inputs.checkpoint), "checkpoint_sha256": SHA_CKPT,
        "registration": registration or {"requested": False, "registered": False,
                                         "outcome": "not_requested", "why": "no --record"},
    }))
    return report


# --------------------------------------------------------------------------- one slot
def test_a_start_while_a_stop_is_still_waiting_is_refused(tmp_path, popen, monkeypatch, inputs):
    """The race the map reproduced: a start accepted during `stopping` launched
    a second process while the first was still ending."""
    monkeypatch.setattr(tm, "STOP_GRACE_SECONDS", 5.0)
    first = FakeProcess(pid=1, ignore_sigint=True)
    calls = popen(first, FakeProcess(pid=2))
    manager = TrainingManager()
    assert manager.start_training(base_start(tmp_path / "ws"))["success"]

    stopper = threading.Thread(target=manager.stop_training)
    stopper.start()
    wait_for(lambda: manager.get_status()["status"] == "stopping")

    again = manager.start_training(base_start(tmp_path / "ws"))
    assert again["success"] is False and "Training is still stopping" in again["error"]
    test = manager.start_test(inputs)
    assert test["success"] is False and "Training is still stopping" in test["error"]
    assert len(calls.calls) == 1, "no second process while the first is ending"

    first.finish(-2)
    stopper.join(10)
    assert manager.get_status()["status"] == "stopped"
    assert manager.active_job() is None


def test_one_gpu_job_at_a_time_across_types(tmp_path, popen, inputs):
    training, test = FakeProcess(pid=1), FakeProcess(pid=2)
    calls = popen(training, test)
    manager = TrainingManager()
    assert manager.start_training(base_start(tmp_path / "ws"))["success"]

    refused = manager.start_test(inputs)
    assert refused["success"] is False
    assert refused["error"].startswith("Training is already running")
    assert "a test run cannot start until it has ended" in refused["error"]

    training.finish(0)
    ended(manager, "training")
    assert manager.start_test(inputs)["success"]
    refused = manager.start_training(base_start(tmp_path / "ws"))
    assert refused["success"] is False
    assert refused["error"].startswith("A test run is already running")
    assert len(calls.calls) == 2
    test.finish(0)


def test_a_stop_never_crosses_job_types(tmp_path, popen, inputs):
    training, test = FakeProcess(pid=1), FakeProcess(pid=2)
    popen(training, test)
    manager = TrainingManager()
    manager.start_training(base_start(tmp_path / "ws"))

    refused = manager.cancel_test()
    assert refused["success"] is False
    assert refused["error"] == ("No test run is running: the GPU job running is training, "
                                "which this stop does not reach")
    assert training.signals == [] and manager.get_status()["status"] == "running"

    training.finish(0)
    ended(manager, "training")
    manager.start_test(inputs)
    refused = manager.stop_training()
    assert refused["success"] is False and refused["error"].startswith("No training is running")
    assert test.signals == [] and manager.get_test_status()["status"] == "running"
    test.finish(0)


def test_the_training_status_shows_a_test_run_in_the_gpu_slot_never_as_training(
        tmp_path, popen, inputs):
    test = FakeProcess(pid=9)
    popen(test)
    manager = TrainingManager()
    manager.start_test(inputs)
    status = manager.get_status()
    assert status["status"] == "idle" and status["pid"] is None
    assert status["gpu"]["busy"] is True and status["gpu"]["job"]["job_type"] == "test"
    test.finish(0)
    ended(manager, "test")
    assert manager.get_status()["gpu"]["busy"] is False


# --------------------------------------------------------------------------- the GPU lock
def test_a_start_is_refused_while_another_process_holds_the_gpu_lock(tmp_path, popen,
                                                                     monkeypatch, inputs):
    root = tmp_path / "workspaces"
    root.mkdir(exist_ok=True)
    _lock_under(monkeypatch, root)
    calls = popen()
    manager = TrainingManager()
    with GpuLock(root / LOCK_FILE_NAME, job_type="training", command="train_model.py").acquire():
        for result in (manager.start_training(base_start(root / "ws")),
                       manager.start_test(inputs)):
            assert result["success"] is False
            assert "is held by a training job (train_model.py" in result["error"]
            assert result["error"].endswith("Nothing was started.")
        assert manager.get_status()["gpu"]["lock"]["held_by"]
    assert calls.calls == []


def test_an_unusable_lock_setting_refuses_every_start(tmp_path, popen, monkeypatch):
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, "relative")
    calls = popen()
    result = TrainingManager().start_training(base_start(tmp_path / "ws"))
    assert result["success"] is False and "The GPU lock cannot be used" in result["error"]
    assert calls.calls == []


def test_a_lock_not_configured_refuses_every_start_before_anything(tmp_path, popen,
                                                                   monkeypatch, inputs):
    """Review of 8242b47, P2-4: with no workspaces root set, the runner
    refuses a start of either type, saying how to configure the lock; nothing
    is started, named or written (it used to keep only its own one-job rule
    while a CLI elsewhere ran unlocked)."""
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    calls = popen()
    manager = TrainingManager()
    for result in (manager.start_training(base_start(tmp_path / "ws",
                                                     run_dir=str(tmp_path / "run"))),
                   manager.start_test(inputs)):
        assert result["success"] is False
        assert result["error"].startswith("The GPU lock cannot be used: "
                                          "No workspaces folder is set, so the GPU lock "
                                          "is not configured")
        assert "§4.11" in result["error"] and result["error"].endswith("Nothing was started.")
    assert calls.calls == [] and manager.run_dir is None and not (tmp_path / "run").exists()
    lock = manager.get_status()["gpu"]["lock"]
    assert lock["unset"] is True and lock["configured"] is False and lock["problem"]


@pytest.mark.parametrize("errno_name", ["EMFILE", "EACCES"])
def test_a_lock_the_system_refuses_to_check_refuses_every_start_in_our_words(
        tmp_path, popen, monkeypatch, caplog, inputs, errno_name):
    """BACKLOG 117, R2 fix round 2 (N1 of the probe of `3816d3be`): with no descriptor
    free, the first step of a GPU start that fails is the GPU lock's own check
    (`gpu_lock._held` opens the lock file), and its refusal said "The GPU lock cannot be
    used: the GPU lock <path> cannot be checked ([Errno 24] Too many open files:
    '<path>') Nothing was started.", logging nothing: R2's words were reached only with
    one to four descriptors free. A training and a test run refused there say the words of
    a start the server could not make, by the cause's class, as a refused process does;
    the status's lock says its class and the next step; the system's text is in the
    service log only. Nothing is started. Fine-tune's children:
    tests/unit/test_finetune_children.py."""
    import errno
    import logging

    from src.utils import gpu_lock

    marker = "S7R2_SYNTHETIC_LOCK_3a7f"
    code = getattr(errno, errno_name)

    def refused(path):
        raise OSError(code, os.strerror(code), f"/srv/{marker}/{LOCK_FILE_NAME}")

    monkeypatch.setattr(gpu_lock, "_held", refused)
    calls = popen()
    manager = TrainingManager()
    with caplog.at_level(logging.WARNING):
        replies = {"training": manager.start_training(base_start(tmp_path / "ws")),
                   "the test run": manager.start_test(inputs)}
        status = manager.get_status()
    for subject, reply in replies.items():
        # No process was tried: another cause says the lock was not checked (O2).
        said = (f"The server has too many open files, so {subject} did not start. Ask the "
                "administrator to check the open-file limit, then try again."
                if errno_name == "EMFILE" else
                f"The server could not check the GPU lock, so {subject} did not start. Ask "
                "the administrator to check the service log for the cause, then try again.")
        assert (reply["success"], reply["error"]) == (False, said)
    assert calls.calls == [] and status["status"] == "idle" and manager.run_dir is None
    shown = json.dumps({"replies": replies, "status": status}, default=str)
    assert [text for text in (marker, "Errno", os.strerror(code)) if text in shown] == []
    assert marker in caplog.text, "the system's text is in the service log"
    assert status["gpu"]["lock"]["refused_by_system"] == (
        "too_many_open_files" if errno_name == "EMFILE" else "other")


def _saved_workspaces_folder(monkeypatch, root: Path) -> Path:
    """The workspaces folder saved in Settings › Data locations, as the deployment
    guides set it, and none in the environment: the lock's location is read from
    the saved settings file. Returns that file."""
    from src.config import deployment_settings as ds

    root.mkdir(parents=True, exist_ok=True)
    settings = Path(os.environ[ds.ENV_SETTINGS_FILE])
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"format": ds.FORMAT,
                                    "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    return settings


@pytest.mark.parametrize("errno_name", ["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"])
def test_a_start_whose_saved_settings_the_system_refuses_says_its_class_and_the_next_goes_ahead(
        tmp_path, popen, monkeypatch, caplog, inputs, errno_name):
    """BACKLOG 120 (the probe of `db264a3a`, N4; Codex's review of 2026-12-19): with the
    workspaces folder saved in Settings and the settings cache cold (Settings rewrote the
    file), a read of the saved file the system refused made every GPU start say "The GPU
    lock cannot be used: The saved settings file <path> cannot be read (OSError: <the
    system's text>): … Fix it in Settings › Data locations. … Nothing was started.",
    logging nothing, and refused every later start from the cache once the cause was gone.
    A shortage of open files says the words of a start the server could not make, another
    cause that the GPU lock was not checked, a permission refusal names the file and who
    corrects it; the system's text is in the service log only; the next start, the cause
    gone, goes ahead with no change to the file and no restart. *Fix round 1 (F1):* a test
    run's start checks its report's place first, by the write rule, against the results
    registry, which that file would hold: not known, so the start says that refusal, in
    the same class's words and step, before the lock is read."""
    import errno
    import logging

    from tests.fixtures.refused_reads import RefusedReads, identity, rewrite

    marker = f"S120_SYNTHETIC_START_{errno_name}"
    code = getattr(errno, errno_name)
    settings = _saved_workspaces_folder(monkeypatch, tmp_path / "workspaces")
    rewrite(settings)
    before = identity(settings)
    refused = RefusedReads(monkeypatch, settings, code, marker)
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    with caplog.at_level(logging.WARNING):
        replies = {"training": manager.start_training(base_start(tmp_path / "ws")),
                   "the test run": manager.start_test(inputs)}
        status = manager.get_status()
    shown = json.dumps({"replies": replies, "status": status}, default=str)
    assert [text for text in (marker, "Errno", "OSError", os.strerror(code)) if text in shown] == []
    cause = {"ENFILE": "EMFILE", "EPERM": "EACCES"}.get(errno_name, errno_name)
    words, step = {
        "EMFILE": ("the server has too many open files", "check the open-file limit"),
        "EIO": ("the system could not read it", "check the service log for the cause"),
        "EACCES": ("permission to read it is denied", "check the file's permissions"),
    }[cause]
    said = {
        "EMFILE": "The server has too many open files, so training did not start. Ask the "
                  "administrator to check the open-file limit, then try again.",
        "EIO": "The server could not check the GPU lock, so training did not start. Ask the "
               "administrator to check the service log for the cause, then try again.",
        "EACCES": f"The GPU lock cannot be checked: The saved settings file {settings} cannot "
                  "be read (permission to read it is denied): the workspaces folder is not "
                  "known. Ask the administrator to check the file's permissions, then try "
                  "again. The GPU lock under it cannot be checked either, so every managed "
                  "GPU job is refused until the file can be read. Nothing was started.",
    }[cause]
    assert (replies["training"]["success"], replies["training"]["error"]) == (False, said)
    assert (replies["the test run"]["success"], replies["the test run"]["error"]) == (False, (
        f"The test report {inputs.registry / 'versions' / inputs.version_label / 'reports'} "
        "cannot be checked against the results registry, so it is not written: The saved "
        f"settings file {settings} cannot be read ({words}): the results registry is not "
        f"known. Ask the administrator to {step}, then try again. Nothing was started."))
    assert calls.calls == [] and status["status"] == "idle" and manager.run_dir is None
    assert marker in caplog.text and str(settings) in caplog.text, "the service log has it"
    refused.armed = False
    again = manager.start_training(base_start(tmp_path / "ws"))
    assert again["success"] is True, again
    assert len(calls.calls) == 1 and identity(settings) == before
    process.finish(0)
    ended(manager, "training")


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_NOFILE is POSIX")
def test_a_start_with_no_descriptor_free_and_the_folder_saved_in_settings_is_refused_then_goes(
        tmp_path, popen, monkeypatch, caplog):
    """BACKLOG 120 (the probe of `db264a3a`, N4, by real exhaustion): the workspaces folder
    saved in Settings and the settings file just rewritten (a cold cache), a training start
    with no descriptor free failed first at reading that file, and said "The GPU lock cannot
    be used: The saved settings file <path> cannot be read (OSError: Too many open files):
    the workspaces folder is not known. Fix it in Settings › Data locations. …", logging
    nothing; with the descriptors back, the same start was refused again from the cache. It
    says the open-file words with the next step, the cause is in the service log, and once
    descriptors are free again the next start goes ahead, with no change to the file and no
    restart."""
    import errno
    import logging

    from tests.fixtures.refused_reads import NoFreeDescriptors, identity, rewrite

    settings = _saved_workspaces_folder(monkeypatch, tmp_path / "workspaces")
    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    calls = popen(first, second)
    manager = TrainingManager()
    warm = manager.start_training(base_start(tmp_path / "ws"))      # imports, caches
    assert warm["success"] is True, warm
    first.finish(0)
    ended(manager, "training")
    rewrite(settings)                                                 # Settings' write
    before = identity(settings)
    reply = None
    with caplog.at_level(logging.WARNING):
        with NoFreeDescriptors():
            reply = manager.start_training(base_start(tmp_path / "ws"))
    status = manager.get_status()
    shown = json.dumps({"reply": reply, "status": status}, default=str)
    assert [text for text in ("Errno", "OSError", os.strerror(errno.EMFILE)) if text in shown] == []
    assert (reply["success"], reply["error"]) == (
        False, "The server has too many open files, so training did not start. Ask the "
               "administrator to check the open-file limit, then try again.")
    assert os.strerror(errno.EMFILE) in caplog.text and str(settings) in caplog.text
    assert len(calls.calls) == 1, "nothing was started"
    again = manager.start_training(base_start(tmp_path / "ws"))
    assert again["success"] is True, again
    assert len(calls.calls) == 2 and identity(settings) == before
    second.finish(0)
    ended(manager, "training")


# --------------------------------------------------------------------------- serving
def test_a_start_is_refused_while_this_service_serves_on_cuda_naming_inference(
        tmp_path, popen, inputs):
    """I8: this service's CUDA inference holds the lock as the serving
    lifecycle takes it (`take_gpu_lock` with `SERVING_JOB_TYPE` and
    `SERVING_COMMAND`, in this process): a start of either type is refused
    naming inference and how to stop it, and nothing is started or unloaded.
    The same description under another pid is another process's holder,
    named as such."""
    calls = popen()
    manager = TrainingManager()
    with take_gpu_lock(SERVING_JOB_TYPE, SERVING_COMMAND):
        for result in (manager.start_training(base_start(tmp_path / "ws")),
                       manager.start_test(inputs)):
            assert result["success"] is False
            assert result["error"].startswith("The GPU is in use by this service's inference")
            assert "stop inference first with POST /api/v1/pipeline/stop" in result["error"]
            assert result["error"].endswith("Nothing was started.")
        with patch.object(tm.os, "getpid", return_value=os.getpid() + 1):
            other = manager.start_training(base_start(tmp_path / "ws"))
    assert "this service's inference" not in other["error"]
    assert "is held by an inference job" in other["error"]
    assert calls.calls == []


def test_serving_refusal_sees_a_job_spawned_before_its_child_takes_the_lock(tmp_path, popen):
    """I3: a job the runner has spawned holds the slot before its process
    has taken the lock (this stand-in never takes it), so a CUDA load that
    reads the slot after taking the lock is refused naming the job; once the
    job has ended, nothing refuses."""
    process = FakeProcess()
    popen(process)
    manager = TrainingManager()
    assert manager.start_training(base_start(tmp_path / "ws"))["success"]
    assert tm.lock_state()["held_by"] is None, "the stand-in took the lock"

    refusal = manager.serving_refusal()

    job = manager._last["training"].job_id
    assert refusal == ("CUDA inference is refused: the GPU is in use, since training is "
                       f"running in this service's job runner (job {job}). Load again once "
                       "it has ended.")
    process.finish(0)
    ended(manager, "training")
    assert manager.serving_refusal() is None


def test_serving_refusal_refuses_while_the_slot_is_closed():
    """The backend stopping (`close`) or restarting (`close_if_idle`):
    nothing new runs on the GPU, CUDA inference included."""
    manager = TrainingManager()
    assert manager.serving_refusal() is None
    assert manager.close_if_idle() is True
    assert "the backend is stopping or restarting" in manager.serving_refusal()
    manager.open()
    manager.close()
    assert "the backend is stopping or restarting" in manager.serving_refusal()


# --------------------------------------------------------------------------- stop
def test_a_stop_escalates_sigint_sigterm_sigkill(tmp_path, popen, monkeypatch):
    for name in ("STOP_GRACE_SECONDS", "TERMINATE_GRACE_SECONDS", "KILL_GRACE_SECONDS"):
        monkeypatch.setattr(tm, name, 0.1)
    stubborn = FakeProcess(pid=3, ignore_sigint=True, ignore_terminate=True)
    popen(stubborn)
    manager = TrainingManager()
    manager.start_training(base_start(tmp_path / "ws"))
    result = manager.stop_training()
    assert stubborn.signals == ["SIGINT", "SIGTERM", "SIGKILL"]
    assert result["success"] is True and result["status"] == "stopped"
    assert manager.get_status()["exit_code"] == -9


def test_a_cancelled_test_run_is_neither_failed_nor_completed(popen, inputs):
    test = FakeProcess(pid=4)
    popen(test)
    manager = TrainingManager()
    manager.start_test(inputs)
    result = manager.cancel_test()
    assert result["success"] is True and result["status"] == "cancelled"
    assert result["outcome"]["kept"] is False, "no report directory was created"
    status = manager.get_test_status()
    assert status["status"] == "cancelled" and status["exit_code"] == -2
    assert status["exit_meaning"] == "ended by SIGINT"


class HeldOutput:
    """A job's output that stays open until released: its monitor waits for it
    after the process has ended (`OUTPUT_GRACE_SECONDS`), as for a job whose
    forked worker keeps the pipe."""

    def __init__(self) -> None:
        self.released = threading.Event()

    def readline(self) -> str:
        self.released.wait(10)
        return ""


class HeldReader(Reader):
    """A report-state reader that takes its time (WP4's reads the ledger and
    hashes files), until released."""

    def __init__(self, kept, registered, why_registered="the reader's registered reason"):
        super().__init__(kept, registered, why_registered=why_registered)
        self.reading = threading.Event()
        self.released = threading.Event()

    def __call__(self, report, **kwargs):
        self.reading.set()
        self.released.wait(10)
        return super().__call__(report, **kwargs)


def test_a_cancel_after_the_run_ended_on_its_own_is_refused_and_keeps_its_ending(
        popen, inputs):
    """Exit 3 (not registered) on its own, its monitor still reading what it
    left: the cancel sends nothing, calls nothing cancelled, and hides no
    failure; the refusal says how the run ended and what it left."""
    process = FakeProcess(pid=8)
    popens = popen(process)
    reader = HeldReader(True, False, "refused: runs disagree")
    manager = TrainingManager(report_state=reader)
    manager.start_test(inputs)
    write_outcome(outcome_path(popens), inputs)
    process.finish(3)
    assert reader.reading.wait(5)
    assert manager.get_test_status()["status"] == "running", "the window: still reading"
    threading.Timer(0.2, reader.released.set).start()

    result = manager.cancel_test()
    assert process.signals == [], "no signal for a process that had ended"
    assert result["success"] is False and result["status"] == "failed"
    assert result["error"].startswith("A test run (job test-")
    assert result["error"].endswith("had already ended on its own (failed, exit code 3) before "
                                    "this stop arrived; nothing was stopped.")
    assert result["outcome"]["kept"] is True and result["outcome"]["registered"] is False
    status = manager.get_test_status()
    assert status["status"] == "failed" and status["error_message"].startswith(
        "Process exited with code 3")


def test_a_training_stop_after_the_process_ended_on_its_own_is_refused(tmp_path, popen):
    """The same window for training: its failure is not turned into "stopped"
    and its failure text is kept."""
    process = FakeProcess(pid=9, output="")
    process.stdout = HeldOutput()
    popen(process)
    manager = TrainingManager()
    manager.start_training(base_start(tmp_path / "ws"))
    process.finish(1)
    threading.Timer(0.2, process.stdout.released.set).start()

    result = manager.stop_training()
    assert process.signals == []
    assert result["success"] is False and result["status"] == "failed"
    assert result["error"].endswith("had already ended on its own (failed, exit code 1) before "
                                    "this stop arrived; nothing was stopped.")
    status = manager.get_status()
    assert status["status"] == "failed"
    assert status["error_message"].startswith("Process exited with code 1")


@pytest.mark.parametrize("own_exit, status", [(0, "completed"), (1, "failed"), (3, "failed")])
def test_a_cancel_that_lands_as_the_run_ends_on_its_own_keeps_that_ending(
        popen, inputs, own_exit, status):
    """The cancel's SIGINT reached a process that then exited with its own
    status: measure_scorer dies by SIGINT when interrupted, so a status of 0
    or more is the run's own ending, never "cancelled"."""
    popen(FakeProcess(pid=5, on_sigint=own_exit))
    manager = TrainingManager()
    manager.start_test(inputs)
    result = manager.cancel_test()
    assert result["status"] == status
    error = manager.get_test_status()["error_message"]
    assert (error is None) if own_exit == 0 else error.startswith(
        f"Process exited with code {own_exit}")


@pytest.mark.parametrize("signal_exit", [-signal.SIGINT, -signal.SIGTERM, -signal.SIGKILL])
def test_a_cancel_that_ends_the_run_by_a_signal_is_cancelled(popen, inputs, signal_exit):
    popen(FakeProcess(pid=5, on_sigint=signal_exit))
    manager = TrainingManager()
    manager.start_test(inputs)
    assert manager.cancel_test()["status"] == "cancelled"
    assert manager.get_test_status()["error_message"] is None


def test_a_cancel_reports_the_run_it_cancelled_not_one_started_since(popen, inputs):
    """A second session's start lands between the stop's end and the reply."""
    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    popen(first, second)

    class Interleaved(TrainingManager):
        def _stop(self, job_type, job_id=None):
            result = super()._stop(job_type, job_id)
            assert self.start_test(inputs)["success"]
            return result

    manager = Interleaved()
    manager.start_test(inputs)
    result = manager.cancel_test()
    assert result["status"] == "cancelled"
    assert result["outcome"] is not None and result["outcome"]["kept"] is False
    assert manager.get_test_status()["status"] == "running", "the second run"
    second.finish(0)


def test_a_training_stop_reads_the_snapshot_of_the_run_it_stopped(tmp_path, popen):
    from src.utils.checkpoint_paths import run_checkpoint_dir

    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    popen(first, second)
    workspace = tmp_path / "ws"

    class Interleaved(TrainingManager):
        def _stop(self, job_type, job_id=None):
            result = super()._stop(job_type, job_id)
            assert self.start_training(base_start(workspace))["success"]
            return result

    manager = Interleaved()
    run_dir = Path(manager.start_training(base_start(workspace))["run_dir"])
    snapshot = run_checkpoint_dir(run_dir) / "last.pt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"not a checkpoint")
    result = manager.stop_training()
    assert manager.run_dir != run_dir, "a second run was started meanwhile"
    assert result["outcome"]["checkpoint"] == str(snapshot)
    second.finish(0)


def test_the_runner_does_not_import_the_composition_root():
    """The deployment's device is read from src.config, not from src.api.main:
    a service never builds the application to read a setting."""
    import ast

    tree = ast.parse(Path(tm.__file__).read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for alias in node.names}
    assert "src.api.main" not in imported and "src.api" not in imported


def test_the_stop_route_does_not_run_on_the_event_loop():
    from src.api.routes import training

    assert not inspect.iscoroutinefunction(training.stop_training)


# --------------------------------------------------------------------------- the test job's inputs
def test_the_test_command_line_comes_from_the_inputs_only(inputs):
    """`--mode` is the protocol asked (`inputs.protocol`), which the CLI
    requires; the listed model's capabilities are judged, never passed."""
    outcome = Path("/tmp/job/outcome.json")
    argv = build_test_argv(inputs, None, outcome)
    assert argv[:2] == [sys.executable, str(tm.PROJECT_ROOT / "scripts" / "measure_scorer.py")]
    assert argv[2:] == [
        "--mode", "disease",
        "--checkpoint", str(inputs.checkpoint), "--data-dir", str(inputs.workspace),
        "--cohort", "mygene2-2026-10", "--registry", str(inputs.registry),
        "--expect-checkpoint-sha256", SHA_CKPT, "--expect-version-sha256", SHA_VERSION,
        "--outcome", str(outcome)]
    assert "--batch-size" not in argv, "the CLI's default stays its one definition"
    from dataclasses import replace

    for name in ("gene", "patients_like_me"):
        # Each protocol asked of a listed model it takes (a finetune carrying its head).
        asked = replace(inputs, protocol=name, task=name,
                        capabilities=described("finetune", name))
        assert asked.reports_dir() == reports(inputs)
        argv = build_test_argv(asked, None, outcome)
        assert argv[argv.index("--mode") + 1] == name and argv.count("--mode") == 1
        assert "--task" not in argv and "--learning-stage" not in argv


def test_the_status_shows_the_protocol_asked_and_the_listed_record(popen, inputs):
    """The protocol asked, and beside it the listed record's stage and task
    (the model's), each under its own key."""
    process = FakeProcess(pid=3)
    popen(process)
    manager = TrainingManager(report_state=Reader(True, False))
    assert manager.start_test(inputs)["success"]
    shown = manager.get_test_status()["inputs"]
    assert (shown["protocol"], shown["learning_stage"], shown["task"]) == (
        "disease", "finetune", "disease")
    summary = inputs.summary()
    assert (summary["protocol"], summary["learning_stage"], summary["task"]) == (
        "disease", "finetune", "disease")
    process.finish(1)
    ended(manager, "test")


def test_every_test_run_writes_its_outcome_to_a_new_file_in_its_own_directory(popen, inputs):
    """`--outcome` names a file that does not exist yet (measure_scorer refuses
    an existing one), in a directory made for this job alone, which is removed
    once the run has ended and been read."""
    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    popens = popen(first, second)
    manager = TrainingManager(report_state=Reader(True, False))
    paths = []
    for process in (first, second):
        assert manager.start_test(inputs)["success"]
        path = outcome_path(popens)
        assert path.parent.is_dir() and not path.exists()
        assert sorted(path.parent.iterdir()) == []
        paths.append(path)
        process.finish(1)
        ended(manager, "test")
        assert not path.parent.exists(), "the job's own directory is removed at its end"
    assert paths[0].parent != paths[1].parent


#: A KG edge set's and a generated split's listed counts (their `cohort.json`'s):
#: what the KG link-prediction and disease protocols need of each.
KG_COUNTS = {"positive_edges": 6, "pairs": 5, "edges_without_negative": 1,
             "message_passing_edges": 40}
GENERATED_COUNTS = {"samples": 5, "diseases": 2}
#: Each non-supplied kind, with a protocol that measures it and the listed counts.
OTHER_KINDS = [(protocols.KG_EDGES, "kg_link_prediction", KG_COUNTS),
               (protocols.GENERATED, "disease", GENERATED_COUNTS)]


def _evidence_setting(monkeypatch, tmp_path, state: str):
    """SHEPHERD_TRAINING_EVIDENCE_DIRS set to an existing directory ("set") or
    to a relative path the setting refuses ("refused"); the directory."""
    directory = tmp_path / "evidence"
    directory.mkdir(exist_ok=True)
    monkeypatch.setenv("SHEPHERD_TRAINING_EVIDENCE_DIRS",
                       str(directory) if state == "set" else "relative/evidence")
    return directory.resolve()


@pytest.mark.parametrize("state", ["set", "refused"])
def test_the_evidence_choice_is_made_once_by_the_version_s_kind(monkeypatch, tmp_path, state):
    """Research comparison Stage 7, item 1: a supplied version takes the
    evidence setting's directories, and a refused setting is its problem; a KG
    edge set or a generated split takes none whatever the setting says, the
    setting is never read for it, and the choice says why, in the words the
    command line's refusal of `--training-evidence` uses."""
    from src.config import server_settings

    directory = _evidence_setting(monkeypatch, tmp_path, state)
    supplied = tm.evidence_choice(protocols.SUPPLIED)
    if state == "set":
        assert supplied == tm.EvidenceChoice(dirs=(directory,))
    else:
        assert supplied.dirs == () and supplied.not_applicable is None
        assert supplied.problem.startswith(
            "The training evidence folders set at start (Ref: SHEPHERD_TRAINING_EVIDENCE_DIRS) "
            "are refused")
    read = []
    monkeypatch.setattr(server_settings, "training_evidence_dirs",
                        lambda *a, **k: read.append(1))
    for kind, _protocol, _counts in OTHER_KINDS:
        choice = tm.evidence_choice(kind)
        assert (choice.dirs, choice.problem, choice.note) == ((), None, None)
        assert choice.not_applicable == protocols.training_evidence_refusal(kind)
        assert protocols.TRAINING_RELATION[kind] in choice.not_applicable
    assert read == [], "the evidence setting was read for a version that takes none"
    assert protocols.training_evidence_refusal(protocols.SUPPLIED) is None


@pytest.mark.parametrize("kind, protocol, counts", OTHER_KINDS, ids=["kg_edges", "generated"])
def test_a_kg_or_generated_start_carries_no_evidence_and_names_its_kind(
        popen, inputs, kind, protocol, counts):
    """A run on a KG edge set or a generated split, its inputs built with the
    runner's choice (which gives such a kind no directory: the test above,
    and the Test page's and the probe's with the setting set and refused),
    starts, and the runner adds no evidence of its own: its command line
    carries no `--training-evidence`. Its status names its kind
    (`version_kind`) and lists no evidence directory."""
    from dataclasses import replace

    asked = replace(inputs, protocol=protocol, version_kind=kind, version_counts=counts,
                    evidence_dirs=tm.evidence_choice(kind).dirs)
    process = FakeProcess(pid=7)
    calls = popen(process)
    manager = TrainingManager(report_state=Reader(True, False))
    assert manager.start_test(asked)["success"]
    (argv,) = calls.calls
    assert "--training-evidence" not in argv and argv[argv.index("--mode") + 1] == protocol
    shown = manager.get_test_status()["inputs"]
    assert (shown["version_kind"], shown["evidence_dirs"]) == (kind, [])
    process.finish(1)
    ended(manager, "test")


@pytest.mark.parametrize("kind, protocol, counts", OTHER_KINDS, ids=["kg_edges", "generated"])
def test_evidence_directories_for_a_kind_that_takes_none_are_refused_before_a_start(
        popen, inputs, kind, protocol, counts):
    """Inputs that carry evidence directories for a KG edge set or a generated
    split are refused by the runner's judgment (`reports_dir`), in the rule's
    words, before a process is started: the command line would refuse them
    after it started."""
    from dataclasses import replace

    asked = replace(inputs, protocol=protocol, version_kind=kind, version_counts=counts,
                    evidence_dirs=(Path("/srv/evidence"),))
    with pytest.raises(ValueError) as refused:
        asked.reports_dir()
    said = protocols.training_evidence_refusal(kind)
    assert str(refused.value) == f"{said} A test run on it is given no evidence directory."
    calls = popen()
    result = TrainingManager().start_test(asked)
    assert result["success"] is False and result["error"].startswith(said)
    assert result["error"].endswith("Nothing was started.") and calls.calls == []
    # The same inputs without the directories start (judged, not launched here).
    assert replace(asked, evidence_dirs=()).reports_dir() == reports(inputs)


def test_the_operators_choices_and_the_evidence_setting_reach_the_command_line(inputs):
    from dataclasses import replace

    chosen = replace(inputs, record=True, deterministic=True,
                     evidence_dirs=(Path("/srv/evidence/a"), Path("/srv/evidence/b")))
    argv = build_test_argv(chosen, "cpu", Path("/tmp/job/outcome.json"))
    assert argv[-8:] == ["--training-evidence", "/srv/evidence/a", "--training-evidence",
                         "/srv/evidence/b", "--device", "cpu", "--record", "--deterministic"]


@pytest.mark.parametrize("setting, device", [(None, None), ("auto", None), ("cpu", "cpu"),
                                             ("cuda", "cuda")])
def test_the_device_is_the_deployments(monkeypatch, setting, device):
    if setting is None:
        monkeypatch.delenv("SHEPHERD_DEVICE")
    else:
        monkeypatch.setenv("SHEPHERD_DEVICE", setting)
    assert tm.deployment_device() == device


@pytest.mark.parametrize("setting", [None, "auto", "cuda"])
def test_a_test_run_on_a_device_this_host_cannot_give_is_refused_before_anything(
        monkeypatch, tmp_path, popen, inputs, setting):
    """T08 flow (T08-flow-11): on a host without CUDA and no device set, a
    Test start was taken, its process spawned, and it failed ("Process exited
    with code 1"; "--device auto requires CUDA" only in its output), while
    Training, Continue, Branch, Fine-tune and the previews refuse such a
    device before anything is spawned. A test start now resolves the
    deployment's device by that one rule (`resolve_training_device`, as each
    start's `_training_device` asks it): refused in a request's words for a
    page with no Device field, the variable only in the trailing Ref, with no
    job directory made, no process spawned and the GPU lock not taken; with
    `cpu` set it starts as before."""
    import src.utils.training_device as td

    monkeypatch.setattr(td, "cuda_visible", lambda: False)      # a host without CUDA
    if setting is None:
        monkeypatch.delenv("SHEPHERD_DEVICE", raising=False)
    else:
        monkeypatch.setenv("SHEPHERD_DEVICE", setting)
    _lock_under(monkeypatch, tmp_path / "root")
    (tmp_path / "root").mkdir()
    made = []
    monkeypatch.setattr(tm.tempfile, "mkdtemp", lambda *a, **k: made.append(a) or "/nowhere")
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    result = manager.start_test(inputs)
    # BACKLOG 84 (the owner's B of 2026-12-01): the consequence first, no step the GUI cannot
    # take (it said "stop the service … and start it with the CPU device"), the development
    # route only in the trailing Ref.
    assert result == {
        "success": False, "status": "idle",
        "error": ("This server has no usable GPU, so tests cannot run here. Nothing was "
                  "started. Ref: SHEPHERD_DEVICE=cpu when the service starts, for development "
                  "only (deployment guide §4.8)")}
    assert tm.measurement_device_refusal(setting) == result["error"].replace(
        " Nothing was started.", "")
    assert calls.calls == [] and made == [] and manager.active_job() is None
    assert probe(tmp_path / "root" / LOCK_FILE_NAME) is None, "no holder of the GPU lock"
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")                # what a development host sets
    monkeypatch.setattr(tm.tempfile, "mkdtemp", lambda *a, **k: str(tmp_path / "job"))
    (tmp_path / "job").mkdir()
    started = manager.start_test(inputs)
    assert started["success"] is True, started
    assert calls.calls[0][calls.calls[0].index("--device") + 1] == "cpu"
    process.finish(0)
    ended(manager, "test")


def test_a_deployment_device_the_cli_cannot_take_refuses_the_start(monkeypatch, popen, inputs):
    """A deployment device a test run cannot take (`cuda:1`; the CLI takes
    auto, cuda or cpu) refuses the start before anything is spawned, in plain
    words first (what is wrong, what the operator can do) and the variable
    only in the trailing Ref (the WebUI skill's §5), as the start's refusal
    of a device this host cannot give says it (`TEST_DEVICE_UNAVAILABLE`).
    The Test page shows the same words, without "Nothing was started.", for
    its Device. On fcc3dea the main text began "SHEPHERD_DEVICE is 'cuda:1'"."""
    monkeypatch.setenv("SHEPHERD_DEVICE", "cuda:1")
    calls = popen()
    result = TrainingManager().start_test(inputs)
    assert result["success"] is False and calls.calls == []
    words, ref = result["error"].split(" Ref: ")
    assert words == (
        "Test runs measure on this service's device, cuda:1, and a test run takes only auto, "
        "cuda or cpu. The Test page has no Device of its own: start the service again with "
        "one of those devices (Settings › Stop service). Nothing was started.")
    assert "SHEPHERD_" not in words and "--device" not in words
    assert ref == "SHEPHERD_DEVICE=cuda:1; scripts/measure_scorer.py --device (deployment guide §4.8)"
    with pytest.raises(ValueError) as refused:
        tm.deployment_device()
    assert str(refused.value) == result["error"].replace(" Nothing was started.", "")


@pytest.mark.parametrize("change, says", [
    ({"checkpoint_sha256": "c" * 12}, "not a full SHA-256"),
    ({"version_sha256": "E" * 64}, "not a full SHA-256"),
    ({"workspace": Path("relative/ws")}, "not an absolute path"),
    ({"evidence_dirs": (Path("evidence"),)}, "not an absolute path"),
    ({"version_label": "../x"}, "version label is refused"),
    ({"registry": Path("registry")}, "not an absolute path"),
    # The measurement asked, judged by the one protocol definition on the
    # listed model's capabilities and the listed version, whoever calls. A name that is not a protocol,
    # whatever it may once have meant, gets the ordinary sentence naming the
    # protocols this build implements.
    ({"protocol": "C"},
     "'C' is not a measurement this build implements: disease, gene, patients-like-me or KG "
     "link prediction. Ref: patients_like_me, kg_link_prediction."),
    ({"protocol": "D"},
     "'D' is not a measurement this build implements: disease, gene, patients-like-me or KG "
     "link prediction. Ref: patients_like_me, kg_link_prediction."),
    ({"protocol": None},
     "None is not a measurement this build implements: disease, gene, patients-like-me or KG "
     "link prediction. Ref: patients_like_me, kg_link_prediction."),
    ({"protocol": "Disease"},
     "'Disease' is not a measurement this build implements: disease, gene, patients-like-me or "
     "KG link prediction. Ref: patients_like_me, kg_link_prediction."),
    # A listed model the protocol does not take: a base (taken by the KG
    # link-prediction protocol, research comparison Stage 5), a head that
    # differs, no record read.
    ({"learning_stage": "base", "task": None, "capabilities": described("base", None)},
     "the disease measurement takes a finetune model with the disease head; this checkpoint "
     "is a base model with no task head. It can be measured by KG link prediction. Ref: "
     "kg_link_prediction."),
    ({"protocol": "gene"},
     "the gene measurement takes a finetune model with the gene head; this checkpoint is a "
     "finetune model with the disease head. It can be measured by disease or KG link "
     "prediction. Ref: kg_link_prediction."),
    ({"learning_stage": None, "task": None, "capabilities": None}, protocols.NO_RECORD),
    # A listed version without what the protocol needs.
    ({"protocol": "gene", "task": "gene", "capabilities": described("finetune", "gene"),
      "version_counts": {"source_cases": 3}},
     "this cohort version lists no causal genes, which the gene measurement needs. Import a "
     "source that lists causal_genes."),
    # A listed version of a kind the protocol does not measure.
    ({"version_kind": "unknown_kind"},
     "the disease measurement does not measure data of kind 'unknown_kind'; it measures a "
     "generated split or a supplied cohort version."),
])
def test_inputs_of_the_wrong_shape_are_refused_before_launch(monkeypatch, popen, inputs,
                                                             change, says):
    """Refused before a job directory is made or anything is spawned, and no
    job is recorded: the reason, then "Nothing was started."."""
    from dataclasses import replace

    calls = popen()
    made = []
    monkeypatch.setattr(tm.tempfile, "mkdtemp", lambda *a, **k: made.append(k) or "/nowhere")
    manager = TrainingManager()
    result = manager.start_test(replace(inputs, **change))
    assert result["success"] is False and says in result["error"]
    assert result["error"].endswith("Nothing was started.")
    assert calls.calls == [] and made == [] and manager._last.get("test") is None


# --------------------------------------------------------------------------- what a test run left
def _run(manager, popen, inputs, *, code=0, make=(), existing=(), outcome=None):
    """One test run: `make` run directories appear in the store during it, and
    `outcome` (keyword arguments for `write_outcome`, or True) is written to the
    file the runner named, before the process ends with `code`."""
    for name in existing:
        (reports(inputs) / name).mkdir(parents=True)
    process = FakeProcess(pid=6)
    popens = popen(process)
    assert manager.start_test(inputs)["success"]
    for name in make:
        (reports(inputs) / name).mkdir(parents=True)
    if outcome is not None:
        write_outcome(outcome_path(popens), inputs, **({} if outcome is True else outcome))
    process.finish(code)
    ended(manager, "test")
    return manager.get_test_status()


def test_what_the_run_published_is_read_from_its_outcome_and_the_disk(popen, inputs):
    """The outcome file names the report and the digest the run published; the
    registration's helper reads kept and registered with that digest."""
    reader = Reader(True, False, why_registered="there is no evaluations.json")
    status = _run(TrainingManager(report_state=reader), popen, inputs, code=3, outcome={
        "registration": {"requested": True, "registered": False, "outcome": "refused",
                         "why": "runs disagree — investigate"}},
        existing=[f"20261019T100000Z-{SHA_CKPT[:12]}-ffffffff"])
    run_dir = reports(inputs) / RUN_ID
    assert reader.asked == [(run_dir / "report.json", inputs.checkpoint, REPORT_SHA)]
    assert status["status"] == "failed" and status["exit_code"] == 3
    # Exit 3 is also a report not as published, which may be gone: "kept" is
    # the outcome's, read from the disk, never the exit status's.
    assert status["exit_meaning"].startswith("measured, but not registered")
    assert "kept: see the outcome" in status["exit_meaning"]
    assert "measured and kept" not in status["exit_meaning"]
    outcome = status["outcome"]
    assert outcome["report_dir"] == str(run_dir) and outcome["kept"] is True
    assert outcome["registered"] is False and outcome["run_outcome"]["report_sha256"] == REPORT_SHA
    assert outcome["summary"] == (
        f"When the run ended, a report was kept at {run_dir}; it was not registered (at that "
        "time: there is no evaluations.json). The run said of its registration: runs disagree — "
        "investigate.")


def test_a_refused_registration_is_said_even_when_the_runs_record_is_found(
        popen, inputs):
    """M5-3 review EVAL-2, by run since K8-6r.2: the record found names this
    run and these bytes, so it was registered meanwhile by another
    registration of this run's report while this run's own --record was
    refused (here, the ledger busy). The card showed "Registered ✓" with no
    word of the refusal; the summary says both, and never that an earlier
    run's record holding the same bytes is this run's."""
    reader = Reader(True, True, why_registered="record 2 in evaluations.json names this run "
                                               "and report")
    status = _run(TrainingManager(report_state=reader), popen, inputs, code=3, outcome={
        "registration": {"requested": True, "registered": False, "outcome": "refused",
                         "why": "the ledger is busy"}})
    outcome = status["outcome"]
    assert outcome["registered"] is True
    run_dir = reports(inputs) / RUN_ID
    assert outcome["summary"] == (
        f"When the run ended, a report was kept at {run_dir}; it was registered (at that time: "
        "record 2 in evaluations.json names this run and report). This run's own registration "
        "was refused: the ledger is busy. "
        "The record found names this run and these report bytes, so this run's report was "
        "registered meanwhile by another registration of it; that says nothing of this run's "
        "refusal.")
    # Not asked to register: the record found is the whole answer.
    status = _run(TrainingManager(report_state=reader), popen, inputs, code=0, outcome={
        "registration": {"requested": False, "registered": False, "outcome": "not_requested",
                         "why": "--record was not given"}})
    assert "own registration was refused" not in status["outcome"]["summary"]


@pytest.mark.parametrize("kept, registered, says", [
    (False, False, "The run published a report at {report}, but when it ended the report was "
                   "not kept: the reader's kept reason."),
    (None, None, "When the run ended, whether the report at {report} was kept could not be "
                 "checked (the reader's kept reason)."),
    (True, True, "When the run ended, a report was kept at {run_dir}; it was registered (at "
                 "that time: the reader's registered reason)."),
])
def test_kept_and_registered_come_from_the_disk_not_the_exit_status(popen, inputs, kept,
                                                                    registered, says):
    """Exit 0 whatever the reader says: kept and registered are the reader's,
    with its reasons, never a cause the runner supposes."""
    status = _run(TrainingManager(report_state=Reader(kept, registered)), popen, inputs,
                  code=0, outcome=True)
    report = reports(inputs) / RUN_ID / "report.json"
    assert status["status"] == "completed"
    assert (status["outcome"]["kept"], status["outcome"]["registered"]) == (kept, registered)
    assert status["outcome"]["summary"].startswith(
        says.format(report=report, run_dir=report.parent))


def test_an_outcome_written_only_at_publication_says_the_run_did_not_finish(popen, inputs):
    status = _run(TrainingManager(report_state=Reader(True, False)), popen, inputs, code=1,
                  outcome={"complete": False})
    assert status["outcome"]["kept"] is True
    assert status["outcome"]["summary"].endswith(
        "Its outcome file is the one written when the report was published: the run did not "
        "get as far as writing it again at its end.")


@pytest.mark.parametrize("content", [b"{not json", b'{"report": 3}', b"[]",
                                     b'{"report": "/r/report.json", "report_sha256": "x"}'])
def test_an_outcome_file_that_cannot_be_read_claims_nothing(popen, inputs, content):
    reader = Reader(True, True)
    process = FakeProcess(pid=6)
    popens = popen(process)
    manager = TrainingManager(report_state=reader)
    manager.start_test(inputs)
    outcome_path(popens).write_bytes(content)
    process.finish(0)
    ended(manager, "test")
    outcome = manager.get_test_status()["outcome"]
    assert reader.asked == []
    assert outcome["kept"] is None and outcome["registered"] is None
    assert "is not one this runner reads" in outcome["summary"]
    assert outcome["summary"].endswith("so what it left cannot be checked.")


def test_no_outcome_file_and_no_new_report_directory_means_nothing_was_published(popen, inputs):
    reader = Reader(True, True)
    status = _run(TrainingManager(report_state=reader), popen, inputs, code=1,
                  make=[f"20261020T100000Z-{'d' * 12}-0a1b2c3d"])  # another checkpoint's
    assert reader.asked == []
    assert status["outcome"]["kept"] is False and status["outcome"]["registered"] is False
    assert status["outcome"]["summary"] == (
        f"No report was published: the run wrote no outcome file and created no report "
        f"directory under {reports(inputs)}, so it kept and registered nothing.")
    assert status["status"] == "failed"


def test_a_report_left_without_an_outcome_file_is_still_found(popen, inputs):
    """A run stopped between publishing its report and writing its outcome
    (the window `--outcome` cannot close) left a report: saying "no report
    was published" would not be true, so the run directory it created is read,
    with no published digest to compare."""
    reader = Reader(True, False)
    status = _run(TrainingManager(report_state=reader), popen, inputs, code=1, make=[RUN_ID])
    run_dir = reports(inputs) / RUN_ID
    assert reader.asked == [(run_dir / "report.json", inputs.checkpoint, None)]
    assert status["outcome"]["kept"] is True
    assert status["outcome"]["summary"].startswith(
        f"The run wrote no outcome file, but a report directory for this checkpoint appeared "
        f"during it: {run_dir}. When the run ended, a report was kept at {run_dir}; it was not "
        "registered")


def test_two_candidate_reports_are_never_guessed_between(popen, inputs):
    reader = Reader(True, True)
    names = [f"20261020T10000{i}Z-{SHA_CKPT[:12]}-0a1b2c3{i}" for i in (1, 2)]
    status = _run(TrainingManager(report_state=reader), popen, inputs, make=names)
    assert reader.asked == []
    assert status["outcome"]["kept"] is None and status["outcome"]["registered"] is None
    assert "cannot be told, so neither is claimed" in status["outcome"]["summary"]


def test_the_runners_reader_is_the_registrations_one_helper(popen, inputs, tmp_path):
    """No reader given: the registration's `report_state` reads the disk. The
    report the outcome names is not there, so it is not kept (never inferred
    from the exit status 0), and with no ledger it is not registered."""
    status = _run(TrainingManager(), popen, inputs, code=0, outcome=True)
    outcome = status["outcome"]
    assert outcome["kept"] is False and outcome["registered"] is False
    assert "but when it ended the report was not kept: there is no" in outcome["summary"]
    assert tm.TrainingManager()._report_state is tm._registration_report_state


def test_a_run_ended_by_sigkill_says_staged_files_may_be_left(popen, inputs, monkeypatch):
    for name in ("STOP_GRACE_SECONDS", "TERMINATE_GRACE_SECONDS", "KILL_GRACE_SECONDS"):
        monkeypatch.setattr(tm, name, 0.1)
    process = FakeProcess(pid=7, ignore_sigint=True, ignore_terminate=True)
    popen(process)
    manager = TrainingManager(report_state=Reader(False, False))
    manager.start_test(inputs)
    (reports(inputs) / f"20261020T100000Z-{SHA_CKPT[:12]}-0a1b2c3d").mkdir(parents=True)
    result = manager.cancel_test()
    assert result["status"] == "cancelled"
    run_dir = reports(inputs) / f"20261020T100000Z-{SHA_CKPT[:12]}-0a1b2c3d"
    assert result["outcome"]["summary"].endswith(
        f"The run was ended by SIGKILL, so staged files (*.tmp) may be left in {run_dir}.")
    assert "ledger" not in result["outcome"]["summary"], "it was not registering"


def test_a_registering_run_ended_by_sigterm_names_the_ledgers_directory_too(
        popen, inputs, monkeypatch):
    """`--record` stages the ledger beside the checkpoint, so that directory is
    named as well as the run directory."""
    from dataclasses import replace

    for name in ("STOP_GRACE_SECONDS", "TERMINATE_GRACE_SECONDS"):
        monkeypatch.setattr(tm, name, 0.1)
    popen(FakeProcess(pid=7, ignore_sigint=True))
    manager = TrainingManager(report_state=Reader(True, False))
    manager.start_test(replace(inputs, record=True))
    run_dir = reports(inputs) / f"20261020T100000Z-{SHA_CKPT[:12]}-0a1b2c3d"
    run_dir.mkdir(parents=True)
    summary = manager.cancel_test()["outcome"]["summary"]
    assert summary.endswith(
        f"The run was ended by SIGTERM, so staged files (*.tmp) may be left in {run_dir}, and, "
        f"as it was registering the report, in {inputs.checkpoint.resolve().parent} beside the "
        "checkpoint's ledger.")


# --------------------------------------------------------------------------- per-job logs
def test_each_job_keeps_its_own_output_tail(tmp_path, popen, inputs):
    training = FakeProcess(pid=1, output="epoch 1\nepoch 2\n")
    test = FakeProcess(pid=2, output="INFO Device: cpu\nReport: x\n")
    popen(training, test)
    manager = TrainingManager()
    manager.start_training(base_start(tmp_path / "ws"))
    training.finish(0)
    ended(manager, "training")
    manager.start_test(inputs)
    test.finish(0)
    ended(manager, "test")
    assert manager.get_log("training")["lines"] == ["epoch 1", "epoch 2"]
    assert manager.get_log("test")["lines"] == ["INFO Device: cpu", "Report: x"]


def test_a_failure_names_the_signal_that_ended_it(tmp_path, popen):
    process = FakeProcess(pid=1, output="CUDA out of memory\n")
    popen(process)
    manager = TrainingManager()
    manager.start_training(base_start(tmp_path / "ws"))
    process.finish(-9)
    ended(manager, "training")
    status = manager.get_status()
    assert status["status"] == "failed"
    assert status["error_message"].startswith("Process ended by SIGKILL")
    assert "CUDA out of memory" in status["error_message"]


@pytest.mark.parametrize("kind, subject", [("test", "the test run"),
                                           ("sources", "the source download")])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EACCES"])
def test_a_process_of_any_kind_that_cannot_start_says_its_cause_in_our_words(
        tmp_path, monkeypatch, caplog, inputs, kind, subject, errno_name):
    """Codex's review of 768e217f, S7-R2: the start branch every job type shares
    said "The <kind> process could not be started: <the exception's text>" (a
    test run's and a data job's too, in the start's answer, the job's status and
    a data job's record). Each kind says its cause's class in its own noun, the
    text in the service log; the job is failed as before. Training's own:
    tests/unit/test_finetune_children.py."""
    import errno
    import logging

    marker = "S7R2_SYNTHETIC_REASON_9c4b"

    def refused(*args, **kwargs):
        raise OSError(getattr(errno, errno_name), marker)

    monkeypatch.setattr("subprocess.Popen", refused)
    manager = TrainingManager()
    records = tmp_path / "records"
    records.mkdir()
    manager.open_records(records)
    with caplog.at_level(logging.ERROR):
        if kind == "test":
            reply = manager.start_test(inputs)
        else:
            reply = manager.start_data_job(kind, job_id=manager.new_job_id(kind), args=[],
                                           inputs={}, owned_paths=[], folders={})
    said = (f"The server has too many open files, so {subject} did not start. Ask the "
            "administrator to check the open-file limit, then try again."
            if errno_name == "EMFILE" else
            f"The server could not start the process for {subject}. Ask the administrator to "
            "check the service log for the cause, then try again.")
    assert (reply["success"], reply["status"], reply["error"]) == (False, "failed", said)
    job = manager._last[kind]
    assert (job.status, job.error_message, job.run_dir) == ("failed", said, None)
    if kind != "test":
        record = json.loads((records / f"{job.job_id}.json").read_text())
        assert (record["status"], record["error_message"]) == ("failed", said)
        assert manager.job_status(job.job_id)["error_message"] == said
    assert marker not in json.dumps(reply)
    assert marker in caplog.text, "the system's text is in the service log"


#: N3 (BACKLOG 122): each errno a test injects, by its class, as a refusal says it, by
#: the operation the system refused ("read", "list", "create").
N3_CLASS = {"EMFILE": "open_files", "ENFILE": "open_files", "EIO": "other",
            "EACCES": "permission", "EPERM": "permission"}
N3_STEP = {"open_files": "check the open-file limit",
           "other": "check the service log for the cause",
           "permission": "check the file's permissions"}


def n3_words(errno_name: str, verb: str) -> tuple[str, str]:
    """The class's words for a refused `verb` and its next step, as N3 says them."""
    refused = N3_CLASS[errno_name]
    words = {"open_files": "the server has too many open files",
             "other": f"the system could not {verb} it",
             "permission": f"permission to {verb} it is denied"}[refused]
    return words, f"Ask the administrator to {N3_STEP[refused]}, then try again."


def _cold_cohort_registry(monkeypatch) -> None:
    """The test run's start finds `src.evaluation.cohort_registry` not loaded yet, as the
    first start of a service that has not listed a cohort version does (the probe of
    wt/s7, N3: the start's import of it); the module and its name are given back after."""
    import src.evaluation

    monkeypatch.delitem(sys.modules, "src.evaluation.cohort_registry", raising=False)
    monkeypatch.delattr(src.evaluation, "cohort_registry", raising=False)


@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_test_run_whose_code_the_system_refuses_to_load_says_its_class_then_goes(
        popen, monkeypatch, caplog, inputs, errno_name):
    """**N3, a module load** (BACKLOG 122; Codex's R9 review of 2026-12-20; the probe of wt/s7,
    N3, probe2_testrun.json): a test run's start loads the cohort registry's code on its first
    use (`TestRunInputs.reports_dir`), and a read of that module the system refused escaped
    `start_test` as the OSError itself, so the page answered with its unexpected error and
    nothing said why. It is refused in our words, at its stage (the code that checks a test
    run could not be loaded), with the class's next step; the service log has the module's
    file and the exception; once the cause is gone the next start loads it and goes ahead."""
    import errno
    import importlib.machinery
    import logging

    marker = f"N3_SYNTHETIC_LOAD_{errno_name}"
    code = getattr(errno, errno_name)
    real = importlib.machinery.SourceFileLoader.get_data
    armed = {"on": True}

    def get_data(loader, path):
        if armed["on"] and Path(path).name.startswith("cohort_registry."):
            raise OSError(code, marker, str(path))
        return real(loader, path)

    _cold_cohort_registry(monkeypatch)
    monkeypatch.setattr(importlib.machinery.SourceFileLoader, "get_data", get_data)
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    with caplog.at_level(logging.WARNING):
        try:
            reply = manager.start_test(inputs)
        except OSError as exc:
            pytest.fail(f"the start raised the system's refusal ({type(exc).__name__})")
    said = json.dumps({"reply": reply, "status": manager.get_test_status()}, default=str)
    assert [text for text in (marker, "Errno", "OSError", "cohort_registry") if text in said] == []
    words, step = n3_words(errno_name, "read")
    assert (reply["success"], reply["status"], reply["error"]) == (False, "idle", (
        f"The server could not load the code that checks a test run ({words}). {step} "
        "Nothing was started."))
    assert calls.calls == [] and manager.get_test_status()["status"] == "idle"
    assert marker in caplog.text and "cohort_registry.py" in caplog.text
    assert len([record for record in caplog.records if record.exc_info
                and marker in str(record.exc_info[1])]) == 1, "logged once, where it is caught"
    armed["on"] = False
    again = manager.start_test(inputs)
    assert again["success"] is True, again
    process.finish(1)
    ended(manager, "test")


@pytest.mark.parametrize("stage", ["the report store", "the outcome's directory"])
@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_test_run_whose_own_places_the_system_refuses_says_its_class_then_goes(
        popen, monkeypatch, caplog, inputs, errno_name, stage):
    """N3, a test run's other steps before its process (BACKLOG 122; the same start as the
    module load): listing the version's report store and making the run's own directory
    said "(<the system's text>)", e.g. "The report store … cannot be listed ([Errno 24] Too
    many open files: '<path>') …". Each says its stage, the class in our words and the next
    step; the service log has the place and the exception; the next start goes ahead."""
    import errno
    import logging
    import tempfile

    marker = f"N3_SYNTHETIC_TEST_PLACE_{errno_name}"
    code = getattr(errno, errno_name)
    armed = {"on": True}
    if stage == "the report store":
        real_listdir = os.listdir

        def listdir(path="."):
            if (armed["on"] and isinstance(path, (str, os.PathLike))
                    and Path(path).name == "reports" and inputs.version_label in str(path)):
                raise OSError(code, marker, str(path))
            return real_listdir(path)

        monkeypatch.setattr(os, "listdir", listdir)
        words, step = n3_words(errno_name, "list")
        said = (f"The report store {reports(inputs)} cannot be listed ({words}), so this run's "
                f"report could not be told from others when it ends. {step} Nothing was started.")
    else:
        real_mkdtemp = tempfile.mkdtemp

        def mkdtemp(*args, **kwargs):
            if armed["on"] and kwargs.get("prefix") == "shepherd-test-job-":
                raise OSError(code, marker, "/tmp/shepherd-test-job-n3")
            return real_mkdtemp(*args, **kwargs)

        monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
        words, step = n3_words(errno_name, "create")
        said = (f"A directory for this run's outcome could not be made ({words}). {step} "
                "Nothing was started.")
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    with caplog.at_level(logging.WARNING):
        reply = manager.start_test(inputs)
    shown = json.dumps({"reply": reply, "status": manager.get_test_status()}, default=str)
    assert [text for text in (marker, "Errno", "OSError") if text in shown] == []
    assert (reply["success"], reply["error"]) == (False, said)
    assert calls.calls == [] and manager.get_test_status()["status"] == "idle"
    assert marker in caplog.text
    armed["on"] = False
    again = manager.start_test(inputs)
    assert again["success"] is True, again
    process.finish(1)
    ended(manager, "test")


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_NOFILE is POSIX")
def test_a_test_run_with_no_descriptor_free_says_our_words_at_each_step_then_goes(
        popen, monkeypatch, caplog, inputs):
    """N3, a module load, by real exhaustion (BACKLOG 122; the probe of wt/s7, N3, k=0): with
    no descriptor free and the cohort registry's code not loaded yet, the start raised
    "OSError: [Errno 24] Too many open files: '<the module's path>'". It says the open-file
    words at the module load; with the code loaded, at the GPU lock's check (S7-R2's
    words); never the system's text; once descriptors are free again the next start goes
    ahead."""
    import errno
    import logging

    from tests.fixtures.refused_reads import NoFreeDescriptors

    _cold_cohort_registry(monkeypatch)
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    assert tm.measurement_device_refusal("cpu") is None        # the device's code, loaded
    replies = {}
    with caplog.at_level(logging.WARNING):
        for when in ("not loaded", "loaded"):
            if when == "loaded":
                import src.evaluation.cohort_registry  # noqa: F401 - loaded, as a listing does
            with NoFreeDescriptors():
                try:
                    replies[when] = manager.start_test(inputs)
                except OSError as exc:
                    replies[when] = f"raised {type(exc).__name__}"
    shown = json.dumps(replies)
    assert [text for text in ("Errno", "OSError", os.strerror(errno.EMFILE)) if text in shown] == []
    assert replies == {
        "not loaded": {"success": False, "status": "idle", "error": (
            "The server could not load the code that checks a test run (the server has too "
            "many open files). Ask the administrator to check the open-file limit, then try "
            "again. Nothing was started.")},
        "loaded": {"success": False, "status": "idle", "error": (
            "The server has too many open files, so the test run did not start. Ask the "
            "administrator to check the open-file limit, then try again.")}}
    assert os.strerror(errno.EMFILE) in caplog.text and "cohort_registry.py" in caplog.text
    assert calls.calls == []
    again = manager.start_test(inputs)
    assert again["success"] is True, again
    process.finish(1)
    ended(manager, "test")


# --------------------------------------------------------------------------- a real child
CHILD = r'''
import signal, sys, time
sys.path.insert(0, sys.argv[1])
from src.utils.gpu_lock import take_gpu_lock
with take_gpu_lock("training", "child.py"):
    print("HELD", flush=True)
    if sys.argv[2] == "ignore":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(600)
'''


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("behaviour, expected_exit", [("plain", -signal.SIGINT),
                                                      ("ignore", -signal.SIGKILL)])
def test_a_real_child_holds_the_lock_and_releases_it_when_stopped(
        tmp_path, monkeypatch, behaviour, expected_exit):
    """The child takes the lock itself; the runner's stop (SIGINT, or SIGKILL
    for a child that ignores the gentler signals) ends it, and the kernel frees
    the lock with it."""
    root = tmp_path / "workspaces"
    root.mkdir()
    _lock_under(monkeypatch, root)
    for name in ("STOP_GRACE_SECONDS", "TERMINATE_GRACE_SECONDS"):
        monkeypatch.setattr(tm, name, 1.0)
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    real_popen = tm.subprocess.Popen

    def launch(argv, **kwargs):
        return real_popen([sys.executable, str(script), str(tm.PROJECT_ROOT), behaviour],
                          **kwargs)

    manager = TrainingManager()
    try:
        with patch("subprocess.Popen", launch):
            assert manager.start_training(base_start(root / "ws"))["success"]
        wait_for(lambda: "HELD" in manager.get_log("training")["lines"], 30)
        pid = manager.get_status()["pid"]
        assert f"pid {pid}" in probe(root / LOCK_FILE_NAME)

        result = manager.stop_training()
        assert result["status"] == "stopped" and manager.get_status()["exit_code"] == expected_exit
        assert probe(root / LOCK_FILE_NAME) is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        _end_real_job(manager)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_child_killed_outside_the_runner_frees_the_slot_and_the_lock(tmp_path, monkeypatch):
    root = tmp_path / "workspaces"
    root.mkdir()
    _lock_under(monkeypatch, root)
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    real_popen = tm.subprocess.Popen

    def launch(argv, **kwargs):
        return real_popen([sys.executable, str(script), str(tm.PROJECT_ROOT), "plain"],
                          **kwargs)

    manager = TrainingManager()
    try:
        with patch("subprocess.Popen", launch):
            manager.start_training(base_start(root / "ws"))
        wait_for(lambda: "HELD" in manager.get_log("training")["lines"], 30)
        os.kill(manager.get_status()["pid"], signal.SIGKILL)  # the OOM killer, say
        ended(manager, "training")
        status = manager.get_status()
        assert status["status"] == "failed" and status["error_message"].startswith(
            "Process ended by SIGKILL")
        assert manager.active_job() is None and probe(root / LOCK_FILE_NAME) is None
    finally:
        _end_real_job(manager)


# --------------------------------------------------------------------------- a cancel as the run starts
#: Imported by `site` while the test run's interpreter starts, before
#: measure_scorer's first line, with Python's own SIGINT handler already in
#: place: it says so, then holds the start until the stop's SIGINT is either
#: delivered here (a KeyboardInterrupt ends the start) or pending (blocked).
_STARTING = '''
import os, pathlib, signal, time
marker = os.environ.get("SHEPHERD_TEST_STARTING")
if marker:
    pathlib.Path(marker).write_text("starting")
    while signal.SIGINT not in signal.sigpending():
        time.sleep(0.01)
'''


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_cancel_that_lands_while_the_run_s_interpreter_starts_is_a_cancel(
        tmp_path, monkeypatch, inputs):
    """The M5 stop race (K8-13): a cancel's SIGINT that landed while a test
    run's interpreter still started (importing `site`, before measure_scorer
    installs its cancel handler) ended the start with exit status 1 ("Fatal
    Python error: init_import_site ... KeyboardInterrupt"), which the runner
    must read as the run's own failure. The run starts with SIGINT blocked
    and measure_scorer takes it once its handler is in place, so the cancel
    is a cancel: ended by SIGINT, with the program's own line, never
    escalated. The cancel is sent once the run is provably inside its start."""
    hold = tmp_path / "hold"
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(_STARTING)
    marker = tmp_path / "starting.txt"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        part for part in (str(hold), os.environ.get("PYTHONPATH")) if part))
    monkeypatch.setenv("SHEPHERD_TEST_STARTING", str(marker))
    monkeypatch.setattr(tm, "STOP_GRACE_SECONDS", 60.0)
    manager = TrainingManager()
    try:
        assert manager.start_test(inputs)["success"]
        wait_for(marker.exists, 60)
        answer = manager.cancel_test()
        job = manager._last["test"]
        said = job.tail()
        assert answer["status"] == "cancelled", (job.exit_code, said[-6:])
        assert job.exit_code == -signal.SIGINT and job.stop_signal == "SIGINT", (
            job.exit_code, job.stop_signal)
        assert any(line.startswith("measure_scorer: cancelled") for line in said), said[-6:]
        assert not any("Fatal Python error" in line for line in said)
    finally:
        _end_real_job(manager, "test")


# --------------------------------------------------------------------------- the branch
# A branch through the one start (ops-wiring round, decisions B1, B2): its one
# preview (`preview_branch`, `run_plan.plan_branch`) judges a request as the
# training process does, in its words, and the start dispatches it through the
# same slot, run directory, configuration file and spawn, bound to the
# preview's read.
@pytest.fixture
def branch_parent(trained_disease_child):
    """The session's trained base: a parent a branch starts from."""
    pytest.importorskip("torch")
    return trained_disease_child


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_a_same_settings_branch_preview_states_no_change(branch_parent):
    from src.config.recipe import branch_settings

    base = branch_parent["base"]
    preview = TrainingManager().preview_branch(str(base), device="cpu",
                                               expected_sha256=_sha256(base))
    assert preview["ok"] is True, preview
    assert (preview["mode"], preview["changes"], preview["sha256"]) == (
        "branch", {}, _sha256(base))
    assert (preview["learning_stage"], preview["task"], preview["architecture"]) == (
        "base", None, "gatv2")
    assert preview["changeable"] == sorted(branch_settings("base"))
    assert "no setting changed" in preview["action"]
    assert "learning_rate" in preview["inherited"] and preview["decoded"] == {}
    changed = TrainingManager().preview_branch(str(base), device="cpu",
                                               requested={"learning_rate": 1e-3})
    assert changed["ok"] is True and changed["changes"] == {
        "learning_rate": {"parent": preview["inherited"]["learning_rate"], "new": 1e-3}}


def _weights_only(base: Path, tmp_path: Path) -> Path:
    import torch

    payload = torch.load(base, map_location="cpu", weights_only=True)
    payload = {key: value for key, value in payload.items()
               if key not in ("config", "optimizer_state_dict", "scheduler_state_dict")}
    payload["checkpoint_kind"] = "weights"
    torch.save(payload, tmp_path / "weights.pt")
    return tmp_path / "weights.pt"


def _without_weights(base: Path, tmp_path: Path) -> Path:
    """The parent's record with no weights in it (`state_dict` None)."""
    import torch

    payload = torch.load(base, map_location="cpu", weights_only=True)
    payload["state_dict"] = None
    torch.save(payload, tmp_path / "noweights.pt")
    return tmp_path / "noweights.pt"


#: Each request a branch refuses, as (the request, whether it is a refusal of
#: its settings themselves, the invalid settings the runner answers 422 for).
#: A request with two refusals hears the one the training process judges
#: first: the parent's stage, task and weights, once it is read, before the
#: settings the request states, judged of the parent's stage and task by the
#: plan (`run_plan.stated_problem`; checkpoint A's verification).
BRANCH_REFUSALS = {
    "off the list": (lambda recorded: {"split_seed": recorded["split_seed"] + 1}, True),
    "an extension": (lambda recorded: {"extend_epochs": 1}, False),
    "weights only": (lambda recorded: {}, False),
    "no weights": (lambda recorded: {}, False),
    "no weights and a setting not read": (lambda recorded: {"task_loss_weight": 0.5}, False),
    "a setting not read": (lambda recorded: {"task_loss_weight": 0.5}, True),
    "another stage": (lambda recorded: {"learning_stage": "finetune", "task": "disease"}, False),
    "two parents": (lambda recorded: {"resume_from": "PARENT"}, True),
    "an invalid value": (lambda recorded: {"learning_rate": -1.0}, True),
}
#: The parent each case branches, where it is not the trained base.
BRANCH_REFUSAL_PARENTS = {"weights only": _weights_only, "no weights": _without_weights,
                          "no weights and a setting not read": _without_weights}


@pytest.mark.parametrize("case", sorted(BRANCH_REFUSALS))
def test_the_branch_previews_refusal_is_the_training_processs(branch_parent, tmp_path, case):
    """The preview refuses what the training process refuses, in its words
    (checkpoint A: one judgement of one request and parent), and says which
    refusals are of the request's settings themselves."""
    import torch

    sys.path.insert(0, str(tm.PROJECT_ROOT / "scripts"))
    import train_model

    base = branch_parent["base"]
    recorded = torch.load(base, map_location="cpu", weights_only=True)["config"]["requested"]
    make, invalid = BRANCH_REFUSALS[case]
    request = {name: (str(base) if value == "PARENT" else value)
               for name, value in make(recorded).items()}
    parent = (BRANCH_REFUSAL_PARENTS[case](base, tmp_path) if case in BRANCH_REFUSAL_PARENTS
              else base)
    stated = {"learning_stage": "base", "device": "cpu", **request}
    preview = TrainingManager().preview_branch(str(parent), device="cpu", requested=stated)
    assert preview["ok"] is False
    assert bool(preview.get("invalid_settings")) is invalid, preview
    fields = {"data_dir": str(branch_parent["data_dir"]), "run_dir": str(tmp_path / "run"),
              "branch_from": str(parent), **stated}
    with pytest.raises(ValueError) as refused:
        train_model.train(train_model.TrainConfig(**fields), set(fields) - {"data_dir", "run_dir"},
                          on_claim=lambda run: pytest.fail(f"a refusal claimed {run}"))
    assert preview["reason"] == str(refused.value)
    assert not (tmp_path / "run").exists()


def test_a_branch_starts_through_the_one_start_bound_to_its_preview(branch_parent, popen,
                                                                     tmp_path):
    """The same slot, run directory, configuration file and spawn as every
    training start: filed under the parent's architecture, its stage the
    parent's, the settings as asked (none for a same-settings branch), the
    process bound to the preview's read (`--expect-parent-sha256`)."""
    import yaml

    base, data_dir = branch_parent["base"], branch_parent["data_dir"]
    calls = popen(FakeProcess(pid=3))
    manager = TrainingManager()
    started = manager.start_training({"data_dir": str(data_dir), "branch_from": str(base),
                                      "device": "cpu"})
    assert started["success"], started
    (argv,) = calls.calls
    assert argv[4:6] == ["--expect-parent-sha256", _sha256(base)]
    written = yaml.safe_load(Path(started["config_path"]).read_text())
    assert written == {"data_dir": str(data_dir), "branch_from": str(base), "device": "cpu",
                       "learning_stage": "base", "run_dir": started["run_dir"]}
    assert Path(started["run_dir"]).parent.name == "gatv2"
    calls.queue.append(FakeProcess(pid=4))
    busy = manager.start_training({"data_dir": str(data_dir), "branch_from": str(base),
                                   "device": "cpu"})
    assert busy["success"] is False and busy["error"].startswith("Training is already running")
    assert len(calls.calls) == 1, "a busy slot started a second process"


def test_a_start_naming_two_parents_is_refused_before_anything(branch_parent, popen):
    from src.utils.run_plan import parents_problem

    base = branch_parent["base"]
    calls = popen()
    config = {"data_dir": str(branch_parent["data_dir"]), "branch_from": str(base),
              "resume_from": str(base), "device": "cpu"}
    refused = TrainingManager().start_training(config, expected_parent_sha256=_sha256(base))
    assert refused["success"] is False and refused["invalid_settings"] is True
    assert refused["error"] == f"{parents_problem(config)} Nothing was started."
    assert calls.calls == []
