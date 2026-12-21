"""
The job runner's two slots: GPU and data (INTERFACE_SPEC §2.7, §5.1)
====================================================================
One runner, one lifecycle, two slots. A data job (a source download batch, a
workspace build) runs in the data slot through the real spawn: it never reads
or takes the GPU lock, needs no CUDA and no workspaces root, never blocks
serving and never shows on the GPU chip; one data job runs at a time (A09).
A stop or a cancel bound to a job id never reaches a job started since
(A08). Stop service and Restart refuse while a data job runs, naming it, and
the shutdown stops both slots' jobs in parallel, leaving no process of
either group (A10). The projections existing clients read keep their shapes.

The data `JOB_TYPES` rows are added by the lanes that add their scripts
(§5.8), so these tests register a data type of their own, ``probe``, whose
script is a real child keeping the child contract (`CHILD`). The package
round's two rows (``package_export``, ``package_import``; 2026-12-01,
`docs/working/packages/SPEC.md` F.3) are data rows like the others; what a
package export reads from the runner (`writing_run_dirs`, `remove_leftovers`)
is tested here too.

Module: tests/unit/test_job_slots.py
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import pytest

pytest.importorskip("fastapi")

import src.api.services.training_manager as tm  # noqa: E402
from src.evaluation import protocols  # noqa: E402
from src.utils.gpu_lock import SERVING_COMMAND, SERVING_JOB_TYPE, WORKSPACES_ROOT_ENV  # noqa: E402
from src.utils.gpu_lock import take_gpu_lock  # noqa: E402
from tests.fixtures.capabilities import described  # noqa: E402
from tests.fixtures.job_processes import FakeProcess, group_members  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
POSIX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process groups: Linux")

# --------------------------------------------------------------------------- a data job type
KIND = "probe"
NOUN = "A probe data job"

#: The probe's child: it keeps the child contract (the runner's --job-id and
#: --progress-file, `JobProgress`), makes the staging paths it is given, says
#: READY, then does what its first argument asks: "sleep" until a cancel's
#: SIGINT (exit 130, its cancelled exit), "ignore-sigint" (a stop goes on to
#: SIGTERM), "fail" (exit 1, a refusal of its own) or "publish" (the stage
#: published, exit 0).
CHILD = r'''
import signal, sys, time
sys.path.insert(0, {repo!r})
from pathlib import Path
from src.utils.job_progress import JobProgress, PUBLISHED

args = sys.argv[1:]
cut = args.index("--job-id")
action, staging = args[0], [Path(a) for a in args[1:cut]]
progress = JobProgress(Path(args[args.index("--progress-file") + 1]))
if action == "ignore-sigint":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
progress.stage("working")
for path in staging:
    path.mkdir(parents=True, exist_ok=True)
    (path / "part").write_text("staged")
print("READY", flush=True)
try:
    if action in ("sleep", "ignore-sigint"):
        time.sleep(600)
    elif action == "fail":
        print("refused: the probe says no", flush=True)
        sys.exit(1)
    elif action == "publish":
        progress.stage(PUBLISHED)
        sys.exit(0)
except KeyboardInterrupt:
    print("cancelled", flush=True)
    sys.exit(130)
'''


def install_probe(monkeypatch, directory: Path) -> str:
    """Write the probe's script into `directory` and register the ``probe``
    data job type for this test."""
    script = Path(directory) / "probe_data_job.py"
    script.write_text(CHILD.format(repo=str(REPO)))
    monkeypatch.setitem(tm.JOB_TYPES, KIND, tm.JobType(
        KIND, NOUN, "No probe data job is running", str(script), "cancelled",
        resource=tm.DATA))
    return KIND


def start_probe(manager, action: str, *, staging: Optional[List[Path]] = None, inputs=None,
                job_id: Optional[str] = None) -> dict:
    """A ``probe`` job started through the runner's one data start."""
    job_id = job_id or manager.new_job_id(KIND)
    staging = list(staging or ())
    return manager.start_data_job(KIND, job_id=job_id,
                                  args=[action, *(str(path) for path in staging)],
                                  inputs=dict(inputs or {}), owned_paths=staging, folders={})


def wait_ready(manager, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while "READY" not in manager.get_log(KIND)["lines"]:
        if time.monotonic() > deadline:
            raise AssertionError(f"the probe job did not start: {manager.get_log(KIND)}")
        time.sleep(0.02)


def end_probe(manager) -> None:
    """The test's own data child ended by its pid if it still runs."""
    job = manager._last.get(KIND)
    if job is None or job.process is None:
        return
    if job.process.poll() is None:
        job.process.kill()
        job.process.wait(timeout=10)
    job.done.wait(30)


@pytest.fixture
def probe(monkeypatch, tmp_path):
    install_probe(monkeypatch, tmp_path)
    manager = tm.TrainingManager()
    yield manager
    end_probe(manager)
    for job in manager._last.values():
        if job.process is not None and job.process.poll() is None:
            job.process.kill()


#: The real class, for a Popen stand-in that starts the data job for real.
REAL_POPEN = subprocess.Popen


def fake_gpu_jobs(monkeypatch, *processes: FakeProcess) -> list:
    """`subprocess.Popen` replaced for the GPU jobs only (training, test
    runs: each takes the next stand-in); a data job's child starts for real."""
    queue, calls = list(processes), []

    def popen(argv, **kwargs):
        calls.append(argv)
        if any(script in str(argv[1]) for script in ("train_model.py", "measure_scorer.py")):
            return queue.pop(0)
        return REAL_POPEN(argv, **kwargs)

    monkeypatch.setattr("subprocess.Popen", popen)
    return calls


def base_start(workspace: Path) -> dict:
    return {"data_dir": str(workspace), "learning_stage": "base", "device": "cpu"}


@pytest.fixture
def test_inputs(tmp_path, monkeypatch):
    """A test run's inputs as the server's lists give them; the deployment's
    device is the CPU, so a test start reaches its slot on any host."""
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    registry = tmp_path / "registry"
    registry.mkdir()
    workspace = tmp_path / "workspaces" / "ws"
    return tm.TestRunInputs(
        registry=registry, version_label="mygene2-2026-10", version_sha256="e" * 64,
        workspace=workspace, checkpoint=workspace / "runs" / "gatv2" / "r1" / "checkpoints" / "b.pt",
        checkpoint_sha256="c" * 64, protocol="disease", learning_stage="finetune",
        task="disease", capabilities=described("finetune", "disease"),
        version_kind=protocols.SUPPLIED,
        version_counts={"source_cases": 3, "ranked_eligible": 3,
                        "genes": {"cases_with_causal_genes": 3,
                                  "cases_with_candidate_genes": 3}})


def _ended(manager, job_type: str) -> None:
    assert manager._last[job_type].done.wait(30), f"the {job_type} job did not end"


# --------------------------------------------------------------------------- A09
@POSIX
def test_a_data_job_starts_with_no_workspaces_root_and_never_blocks_serving(probe, monkeypatch,
                                                                           tmp_path):
    """A09, C2: with no workspaces root the GPU lock is not configured, which
    refuses every GPU start; it used to refuse every start. A data job starts
    through the real spawn, holds only the data slot (no GPU chip, no serving
    refusal), and a second data job is refused with the first one's noun."""
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    gpu = probe.start_training(base_start(tmp_path / "ws"))
    assert gpu["success"] is False and gpu["error"].startswith("The GPU lock cannot be used")

    started = start_probe(probe, "sleep")
    assert started == {"success": True, "job_id": started["job_id"], "status": "running",
                       "error": None}
    wait_ready(probe)
    assert probe.serving_refusal() is None
    assert probe.active_job() is None and probe.gpu_state()["busy"] is False
    assert probe.get_status()["status"] == "idle" and probe.get_test_status()["status"] == "idle"
    assert probe.busy_reason() is None
    assert probe.busy_reason(tm.DATA) == (f"a probe data job is running in this service's job "
                                          f"runner (job {started['job_id']})")

    second = start_probe(probe, "sleep")
    assert second["success"] is False
    assert second["error"] == (f"A probe data job is already running (job {started['job_id']}); "
                               "one data job runs at a time, so a probe data job cannot start "
                               "until it has ended. Nothing was started.")
    assert probe.job_status(second["job_id"]) is None, "the refused job left nothing"
    # JOBS-R4: the refusal's status is the refused job's own (it never
    # started), not the running job's ("running").
    assert second["status"] == "idle", second

    cancelled = probe.cancel_job(started["job_id"])
    assert cancelled["success"] is True and cancelled["status"] == "cancelled", cancelled
    status = probe.job_status(started["job_id"])
    assert status["status"] == "cancelled" and status["exit_code"] == 130
    assert status["kind"] == KIND and status["noun"] == NOUN and status["resource"] == tm.DATA


#: Imported by `site` while the data job's interpreter starts, before its
#: script's first line, with Python's own SIGINT handler already in place: it
#: says so, then holds the start until the cancel's SIGINT is either delivered
#: here (a KeyboardInterrupt ends the start, exit 1) or pending (held).
STARTING = """
import os, pathlib, signal, time
marker = os.environ.get("SHEPHERD_TEST_STARTING")
if marker:
    pathlib.Path(marker).write_text("starting")
    while signal.SIGINT not in signal.sigpending():
        time.sleep(0.01)
"""


@POSIX
def test_a_cancel_that_lands_while_a_data_job_s_interpreter_starts_is_a_cancel(
        probe, monkeypatch, tmp_path):
    """JOBS-R2, as K8-13 for a test run: a cancel's SIGINT that landed while
    a data job's interpreter still started ended the start with exit status
    1 ("Fatal Python error: init_import_site ... KeyboardInterrupt"), which
    reads as the job's own failure. The child now starts with SIGINT held
    and takes it when it builds its JobProgress, so the cancel is a cancel:
    ended by the SIGINT, never escalated. The cancel is sent once the child
    is provably inside its start."""
    hold = tmp_path / "hold"
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(STARTING)
    marker = tmp_path / "starting.txt"
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        part for part in (str(hold), os.environ.get("PYTHONPATH")) if part))
    monkeypatch.setenv("SHEPHERD_TEST_STARTING", str(marker))
    monkeypatch.setattr(tm, "STOP_GRACE_SECONDS", 60.0)
    started = start_probe(probe, "sleep")
    assert started["success"], started
    deadline = time.monotonic() + 60
    while not marker.exists():
        assert time.monotonic() < deadline, "the probe's interpreter did not start"
        time.sleep(0.02)
    answer = probe.cancel_job(started["job_id"])
    job = probe._last[KIND]
    said = job.tail()
    assert answer["status"] == "cancelled", (job.exit_code, said[-6:])
    status = probe.job_status(started["job_id"])
    assert status["status"] == "cancelled" and status["exit_code"] in (130, -signal.SIGINT), (
        status, said[-6:])
    assert job.stop_signal == "SIGINT", job.stop_signal
    assert not any("Fatal Python error" in line for line in said), said[-6:]


@POSIX
def test_a_data_job_runs_while_this_service_s_inference_holds_the_gpu_lock(probe, tmp_path):
    """A09: the GPU lock held by a CUDA holder (this service's inference, as
    the serving lifecycle takes it) refuses a GPU start naming inference; a
    data job starts all the same, and never reads the lock."""
    with take_gpu_lock(SERVING_JOB_TYPE, SERVING_COMMAND):
        gpu = probe.start_training(base_start(tmp_path / "ws"))
        assert gpu["success"] is False
        assert gpu["error"].startswith("The GPU is in use by this service's inference")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tm, "lock_state", lambda: pytest.fail("a data start read the lock"))
            started = start_probe(probe, "sleep")
        assert started["success"] is True, started
        wait_ready(probe)
        assert probe.serving_refusal() is None
    assert probe.cancel_job(started["job_id"])["status"] == "cancelled"


@POSIX
def test_the_two_slots_run_side_by_side_and_each_refuses_its_own_kind(probe, monkeypatch,
                                                                     tmp_path, test_inputs):
    """A09: a GPU job and a data job run at once; a GPU start is still
    refused while a GPU job runs, naming it, and a data start while a data
    job runs; serving reads the GPU slot only."""
    training = FakeProcess(pid=4242)
    calls = fake_gpu_jobs(monkeypatch, training)
    assert probe.start_training(base_start(tmp_path / "ws"))["success"]
    started = start_probe(probe, "sleep")
    assert started["success"] is True, started
    wait_ready(probe)

    test = probe.start_test(test_inputs)
    assert test["success"] is False and test["error"].startswith("Training is already running")
    assert "one GPU job runs at a time" in test["error"]
    assert "CUDA inference is refused" in probe.serving_refusal()
    assert start_probe(probe, "sleep")["error"].startswith("A probe data job is already running")
    assert [job["resource"] for job in probe.running_jobs()] == [tm.GPU, tm.DATA]

    training.finish(0)
    _ended(probe, "training")
    assert probe.serving_refusal() is None and probe.busy_reason(tm.DATA) is not None
    assert probe.cancel_job(started["job_id"])["success"] is True
    assert len([argv for argv in calls if "train_model.py" in str(argv[1])]) == 1


def test_a_busy_check_of_a_resource_the_runner_has_not_is_refused():
    """An Apply gate that names a resource the runner has not never passes
    silently (`run_with_slots`'s `busy`)."""
    manager = tm.TrainingManager()
    with pytest.raises(ValueError, match="not a resource of the job runner"):
        manager.busy_reason("imports")
    seen = manager.run_with_slots(lambda busy: (busy(tm.GPU), busy(tm.DATA)))
    assert seen == (None, None)
    with pytest.raises(ValueError, match="not a resource of the job runner"):
        manager.run_with_slots(lambda busy: busy("imports"))
    manager.close()
    assert manager.run_with_slots(lambda busy: (busy(tm.GPU), busy(tm.DATA))) == (
        "the backend is stopping or restarting", "the backend is stopping or restarting")


# --------------------------------------------------------------------------- A08
def test_a_cancel_bound_to_an_ended_run_never_reaches_the_next_one(monkeypatch, test_inputs):
    """A08: test run A ends and test run B starts. A cancel bound to A
    (`cancel_test(job_id=A)`, `cancel_job(A)`) is refused and B runs on; it
    used to reach whichever run held the slot."""
    first, second = FakeProcess(pid=11), FakeProcess(pid=12)
    fake_gpu_jobs(monkeypatch, first, second)
    manager = tm.TrainingManager()
    a = manager.start_test(test_inputs)["job_id"]
    first.finish(0)
    _ended(manager, "test")
    b = manager.start_test(test_inputs)["job_id"]
    assert a != b

    refused = manager.cancel_test(job_id=a)
    assert refused["success"] is False
    assert refused["error"] == (f"A test run (job {a}) is no longer running; the one running now "
                                f"(job {b}) was started since and is not stopped by this "
                                "request.")
    refused = manager.cancel_job(a)
    assert refused["success"] is False and refused["status"] is None
    assert refused["error"] == f"No job {a} is known to this service; nothing was cancelled."
    assert second.signals == [] and manager.get_test_status()["status"] == "running"

    assert manager.cancel_test(job_id=b)["status"] == "cancelled"
    again = manager.cancel_test(job_id=b)
    assert again["success"] is False
    assert again["error"] == f"A test run (job {b}) has already ended (cancelled); nothing was stopped."


def test_a_stop_bound_to_an_ended_training_never_stops_the_next_one(monkeypatch, tmp_path):
    """A08, the Training run bar: the page showed training A, which ended,
    and training B started before the confirmation arrived. The confirmed
    Stop is bound to A (`confirm_stop` passes the id it shows), so B runs on;
    it used to stop B."""
    import src.webui.components.training_console as tc

    first, second = FakeProcess(pid=21), FakeProcess(pid=22)
    fake_gpu_jobs(monkeypatch, first, second)
    manager = tm.TrainingManager()
    monkeypatch.setattr(tc, "training_manager", manager)
    a = manager.start_training(base_start(tmp_path / "ws"))["job_id"]
    shown = manager.get_status()
    first.finish(0)
    _ended(manager, "training")
    b = manager.start_training(base_start(tmp_path / "ws"))["job_id"]

    # The page's confirmation, answered from the status it showed (job A).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(manager, "get_status", lambda: shown)

        class Allowed:
            allowed = True

        notice, mode = tc.confirm_stop(Allowed(), {"confirm": a})
    assert second.signals == [], "the confirmation stopped the training started since"
    assert "Not stopped" in notice and f"(job {a}) is no longer running" in notice
    assert mode["confirm"] is None
    assert manager._last["training"].job_id == b and manager._last["training"].status == "running"
    refused = manager.stop_training(job_id=a)
    assert refused["success"] is False and f"(job {a}) is no longer running" in refused["error"]
    assert second.signals == []
    second.finish(0)


def test_a_stop_that_cannot_reach_the_process_says_so_in_words_its_type_the_ref(monkeypatch,
                                                                                tmp_path):
    """RAW-STOP-1 (the review of LR3a): a stop whose signal the system refused said the raw
    exception on the Training run bar ("Not stopped: [Errno 13] Permission denied: '/srv/x'") and
    kept it as the job's error. The refusal is plain words with the exception's type as the
    reference; its text is the service log's. The job keeps its slot as stopping until its
    process ends."""
    import src.webui.components.training_console as tc

    process = FakeProcess(pid=41)
    fake_gpu_jobs(monkeypatch, process)
    manager = tm.TrainingManager()
    monkeypatch.setattr(tc, "training_manager", manager)
    job = manager.start_training(base_start(tmp_path / "ws"))["job_id"]

    def refused(job, process):
        raise PermissionError(13, "Permission denied", "/srv/x")

    manager._end_process = refused

    class Allowed:
        allowed = True

    notice, _mode = tc.confirm_stop(Allowed(), {"confirm": job})
    assert "Not stopped" in notice and "Ref: PermissionError" in notice, notice
    status = manager.get_status()
    assert status["status"] == "stopping", status
    process.finish(-15)
    _ended(manager, "training")
    kept = manager.get_status()["error_message"]
    for said in (notice, kept):
        assert not any(raw in said for raw in ("Errno", "Permission denied", "/srv/x")), said


def test_get_log_gives_the_job_asked_for_or_refuses(monkeypatch, tmp_path):
    """`get_log` keeps its dict; with `job_id` it gives that job's tail, or
    refuses with no lines, never another job's output."""
    process = FakeProcess(pid=31, output="epoch 1\nepoch 2\n")
    fake_gpu_jobs(monkeypatch, process)
    manager = tm.TrainingManager()
    job = manager.start_training(base_start(tmp_path / "ws"))["job_id"]
    process.finish(0)
    _ended(manager, "training")
    assert manager.get_log("training") == {"job_type": "training", "job_id": job,
                                           "lines": ["epoch 1", "epoch 2"]}
    assert manager.get_log("training", job_id=job)["lines"] == ["epoch 1", "epoch 2"]
    other = "training-20261129-000000-abcdef"
    refused = manager.get_log("training", job_id=other)
    assert refused["job_id"] == other and refused["lines"] == []
    assert "is not kept" in refused["error"]
    assert manager.get_log("test") == {"job_type": "test", "job_id": None, "lines": []}


# --------------------------------------------------------------------------- R-INT1-2
#: What a training job's script printed as it died: a progress line, its own
#: error line, then Python's traceback, whose loader text holds a device, an
#: address, markup and a server path over two lines, chained to a second one.
_DIED = ("epoch 1: loss 0.50\n"
         "2026-12-08 10:00:00,000 - __main__ - ERROR - Training failed\n"
         "Traceback (most recent call last):\n"
         '  File "/srv/shepherd/src/training/trainer.py", line 412, in fit\n'
         "    batch = batch.to(device)\n"
         "RuntimeError: CUDA error on cuda:0 reading 10.20.30.40:29500 <img src=x onerror=alert(1)>\n"
         "while reading /srv/shepherd/workspaces/demo/model.pt <b>held</b>\n"
         "\n"
         "During handling of the above exception, another exception occurred:\n"
         "\n"
         "Traceback (most recent call last):\n"
         '  File "/srv/shepherd/src/utils/checkpoint_io.py", line 88, in read_checkpoint\n'
         "_pickle.UnpicklingError: invalid load key, '<' at 10.20.30.40:29500.\n")
#: A test run's: measure_scorer's refusal of a checkpoint torch cannot parse, as
#: it prints it (`UnparseableCheckpoint`), then an error it does not refuse.
_REFUSED = ("measure_scorer: refused: /srv/shepherd/workspaces/demo/given.pt: the file cannot "
            "be read as a checkpoint; Ref: UnpicklingError. Nothing was written.")
_TEST_DIED = (f"{_REFUSED}\n"
              "Traceback (most recent call last):\n"
              '  File "/srv/shepherd/scripts/measure_scorer.py", line 2370, in _run_as_program\n'
              "torch.OutOfMemoryError: CUDA out of memory on cuda:0 at 10.20.30.40:29500 "
              "<script>alert(1)</script>\n")
#: What none of a job's tail, its error message, the API's view of it or a
#: page's card may hold of what its script printed.
_RAW = ("cuda:0", "10.20.30.40", "29500", "<img", "onerror", "<b>held", "<script>", "/srv/shepherd/src",
        "trainer.py", "invalid load key", "while reading", "Traceback", "During handling",
        "CUDA error", "out of memory")


def test_a_jobs_traceback_is_one_line_in_its_tail_and_whole_in_the_service_log(
        monkeypatch, tmp_path, test_inputs, caplog):
    """R-INT1-2, decided by the planner under LR-S 三 (2026-12-08): a job's own
    output tail was its error message (`_failure_text`), the API's view of the
    job and the "Last output" of Training's banner and Test's card, with the
    traceback a script died with whole in it (a device, an address, markup, a
    server path), paths redacted by the pages and nothing else. The one rule
    where the output is read (`training_manager.OutputTail`) keeps the job's
    own lines, its refusal's words among them, and says each traceback as one
    line naming the last exception's type and where the whole output is (the
    service log, under the job's id, every line of it). Fails on f660010."""
    import logging

    from src.webui.components import test_page as tp
    from src.webui.components import training_console as tc

    caplog.set_level(logging.INFO, logger=tm.logger.name)
    trained, tested = FakeProcess(pid=41, output=_DIED), FakeProcess(pid=42, output=_TEST_DIED)
    fake_gpu_jobs(monkeypatch, trained, tested)
    manager = tm.TrainingManager()
    job = manager.start_training(base_start(tmp_path / "ws"))["job_id"]
    trained.finish(1)
    _ended(manager, "training")
    run = manager.start_test(test_inputs)["job_id"]
    tested.finish(1)
    _ended(manager, "test")

    said = (f"An unexpected error, written to the service log with this job's whole output "
            f"(job {job}); Ref: UnpicklingError")
    assert manager.get_log("training")["lines"] == [
        "epoch 1: loss 0.50", "2026-12-08 10:00:00,000 - __main__ - ERROR - Training failed", said]
    status = manager.get_status()
    assert status["status"] == "failed"
    assert status["error_message"] == ("Process exited with code 1\n\n--- Last output ---\n"
                                       "epoch 1: loss 0.50\n2026-12-08 10:00:00,000 - __main__ - "
                                       f"ERROR - Training failed\n{said}")
    banner, _key = tc._build_error_banner_payload(status, None)
    tested_said = (f"An unexpected error, written to the service log with this job's whole "
                   f"output (job {run}); Ref: OutOfMemoryError")
    assert manager.get_log("test")["lines"] == [_REFUSED, tested_said]
    test_status = manager.get_test_status()
    assert test_status["error_message"].endswith(f"--- Last output ---\n{_REFUSED}\n{tested_said}")
    card = tp.job_body_html(tp.read_job(manager=manager), [], ("idle", ""))
    assert "Ref: UnpicklingError" in banner and "Ref: OutOfMemoryError" in card
    assert "the file cannot be read as a checkpoint; Ref: UnpicklingError" in card
    shown = {"training tail": "\n".join(manager.get_log("training")["lines"]),
             "training status": str(status), "Training's banner": banner,
             "test tail": "\n".join(manager.get_log("test")["lines"]),
             "test status": str(test_status), "Test's card": card}
    leaked = {where: [raw for raw in _RAW if raw in text] for where, text in shown.items()}
    assert leaked == {where: [] for where in shown}, leaked
    # The service log holds every line each job printed, under its id.
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for line in _DIED.splitlines():
        assert f"[training {job}] {line}" in logged, line
    for line in _TEST_DIED.splitlines():
        assert f"[test {run}] {line}" in logged, line


def test_a_running_jobs_progress_reads_at_once_and_a_traceback_only_once_it_ends():
    """The tail of a running job (`OutputTail`): each line of its own is kept
    as it comes; a traceback is held until the program's next own line (or
    the output's end) and is then one line; a refusal after it keeps its
    words."""
    tail = tm.OutputTail("test-20261208-000000-abcdef")
    assert tail.feed("INFO measure_scorer: ranked 12 of 30 cases") == [
        "INFO measure_scorer: ranked 12 of 30 cases"]
    assert tail.feed("Traceback (most recent call last):") == []
    assert tail.feed('  File "x.py", line 1, in <module>') == []
    assert tail.feed("ValueError: a <b>loader's</b> words") == []
    assert tail.feed("on a second line") == []
    assert tail.feed("measure_scorer: refused: the version changed. Nothing was written.") == [
        "An unexpected error, written to the service log with this job's whole output "
        "(job test-20261208-000000-abcdef); Ref: ValueError",
        "measure_scorer: refused: the version changed. Nothing was written."]
    assert tail.close() == []
    assert tail.feed("Traceback (most recent call last):") == []
    assert tail.feed('  File "x.py", line 2') == []
    assert tail.close() == [
        "An unexpected error, written to the service log with this job's whole output "
        "(job test-20261208-000000-abcdef)"]


def test_a_logged_traceback_ends_at_its_mark_and_an_interpreters_at_the_jobs_own_line():
    """Where a traceback in a job's output ends (the review of lane G, LR2G-TAIL-1 and -2).
    **One a job script logged** (``exc_info``) and went on after: the job scripts' formatter
    (`logger.JobLogFormatter`, set up by `logger.job_logging`) draws its every line after its mark,
    so it ends at the first line without it, whatever the script prints next (a blank line, a
    result, an indented line of a report), and a message's next line that starts like a log record
    stays the message's. **One the interpreter printed**: an exception group is one too, named by
    its own type (its tree passed through whole before), and it ends only at a record in a job
    script's own format, never at a message line that merely starts with a level word. Real
    tracebacks, formatted by Python's own code."""
    import io
    import logging
    import traceback

    from src.utils.logger import TRACEBACK_MARK, JobLogFormatter

    job = "package_export-20261208-000000-abcdef"
    tail = tm.OutputTail(job)

    def read(lines):
        return [kept for line in lines for kept in tail.feed(line)] + tail.close()

    leaky = "cuda:0 at 10.20.30.40 <b>held</b>\nERROR: /srv/secret/config.yaml cannot be opened"
    printed = io.StringIO()
    handler = logging.StreamHandler(printed)
    handler.setFormatter(JobLogFormatter("%(levelname)s %(name)s: %(message)s"))
    log = logging.getLogger("tests.job_tail")
    log.addHandler(handler)
    log.propagate = False
    try:
        try:
            raise RuntimeError(leaky)
        except RuntimeError:
            log.warning("A checkpoint could not be read", exc_info=True)
    finally:
        log.removeHandler(handler)
    logged = printed.getvalue().splitlines()
    assert logged[0] == "WARNING tests.job_tail: A checkpoint could not be read"
    assert all(line.startswith(TRACEBACK_MARK) for line in logged[1:]) and len(logged) > 3, logged
    output = ["Exporting demo (job x).", *logged, "", "Report: written", "  coverage: 12 ranked"]
    assert read(output) == ["Exporting demo (job x).", logged[0],
                            tm.unexpected_output_line(job, "RuntimeError"), "", "Report: written",
                            "  coverage: 12 ranked"]
    assert read([*logged, "Not exported: the run r1 holds model.pt."]) == [
        logged[0], tm.unexpected_output_line(job, "RuntimeError"), "Not exported: the run r1 holds model.pt."]

    try:
        raise ExceptionGroup("two", [ValueError("cuda:0 at 10.0.0.1 <b>x</b>"), KeyError("/srv/y")])
    except ExceptionGroup as group:
        grouped = "".join(traceback.format_exception(group)).splitlines()
    assert "Exception Group Traceback" in grouped[0], grouped
    own = "2026-12-08 10:00:01,000 - __main__ - ERROR - Training failed"
    assert read([*grouped, own]) == [tm.unexpected_output_line(job, "ExceptionGroup"), own]

    try:
        raise RuntimeError(leaky)
    except RuntimeError as error:
        died = "".join(traceback.format_exception(error)).splitlines()
    assert died[-1].startswith("ERROR: /srv/secret"), died
    assert read([*died, own]) == [tm.unexpected_output_line(job, "RuntimeError"), own]
    assert read(died) == [tm.unexpected_output_line(job, "RuntimeError")]


def test_a_traceback_logged_with_a_refusal_said_by_its_class_is_the_service_logs_alone():
    """**K01 part 2, fix round 2 (P1-1; BACKLOG 123, 2026-12-21)**: a job that says a refusal by
    its class itself (a read the system refused, N3's words and step as its last words) logs the
    exception once, its record marked as said (``extra={logger.SAID: True}``): the job scripts'
    formatter draws that traceback after `logger.SAID_MARK`, and the tail keeps none of it and
    says no line for it, so the job's record, its status and the page read the job's own words,
    never "An unexpected error … Ref: PermissionError" (the build's refused read of hp.obo said
    that line at ba21901c). A traceback logged without the mark, before or after it, is still
    one line. Real tracebacks, formatted by Python's own code."""
    import io
    import logging

    from src.utils import logger as job_logger

    job = "build-20261221-000000-abcdef"
    printed = io.StringIO()
    handler = logging.StreamHandler(printed)
    handler.setFormatter(job_logger.JobLogFormatter("%(levelname)s %(name)s: %(message)s"))
    log = logging.getLogger("tests.job_tail_said")
    log.addHandler(handler)
    log.propagate = False
    try:
        try:
            raise PermissionError(13, "SYSTEM_TEXT", "/srv/store/hpo/abc/hp.obo")
        except PermissionError as error:
            log.warning("The HPO ontology (hp.obo) cannot be read (permission to read it is "
                        "denied): /srv/store/hpo/abc/hp.obo", exc_info=error,
                        extra={job_logger.SAID: True})
        said_lines = printed.getvalue().splitlines()
        printed.seek(0)
        printed.truncate()
        try:
            raise RuntimeError("a loader's words")
        except RuntimeError:
            log.warning("A checkpoint could not be read", exc_info=True)
        unsaid_lines = printed.getvalue().splitlines()
    finally:
        log.removeHandler(handler)
    # K01 part 2, fix round 5 (the fifth probe's F5, 2026-12-21): the said record's own line is
    # drawn after the mark too, so the tail keeps none of it. Its line named the file by its server
    # path ("… WARNING - /…/hpo/<sha>/hp.obo cannot be read (…)."), which every refusal's job record,
    # status and tail held above the job's words; the service log keeps the whole record.
    assert said_lines[0].startswith(job_logger.SAID_MARK + "WARNING tests.job_tail_said: The HPO")
    assert len(said_lines) > 3 and all(line.startswith(job_logger.SAID_MARK)
                                       for line in said_lines), said_lines
    assert any("SYSTEM_TEXT" in line for line in said_lines[1:])
    words = ("The HPO ontology (hp.obo) cannot be read (permission to read it is denied). Ask the "
             "administrator to check the file's permissions, then try again. Nothing was written.")
    tail = tm.OutputTail(job)
    kept = [k for line in ["Loading ontologies...", *said_lines, words] for k in tail.feed(line)]
    assert kept + tail.close() == ["Loading ontologies...", words]
    tail = tm.OutputTail(job)
    kept = [k for line in [*unsaid_lines, *said_lines, words] for k in tail.feed(line)]
    assert kept + tail.close() == [unsaid_lines[0], tm.unexpected_output_line(job, "RuntimeError"),
                                   words]
    assert "/srv/store" not in " ".join(kept)
    assert unsaid_lines[1].startswith(job_logger.TRACEBACK_MARK)



#: A job script's child that logs a refusal it says by its class, then says it (the build's last words).
_SAID_CHILD = """
import logging, sys
from src.utils.logger import SAID, job_logging
job_logging("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
log = logging.getLogger("src.kg.workspace_build")
try:
    raise PermissionError(13, "SYSTEM_TEXT", "/srv/store/genes_to_phenotype/abc/genes_to_phenotype.txt")
except PermissionError as error:
    log.warning("The gene annotation file (genes_to_phenotype.txt) cannot be read (permission to read "
                "it is denied): /srv/store/genes_to_phenotype/abc/genes_to_phenotype.txt",
                exc_info=error, extra={SAID: True})
print(sys.stderr.encoding)
sys.stderr.write(sys.argv[1] + "\\n")
"""


def test_a_refusal_said_by_its_class_is_kept_out_of_the_tail_whatever_the_locales_encoding():
    """**K01 part 2, fix round 3 (the third probe's C; BACKLOG 123, 2026-12-21)**: the mark a said
    refusal's traceback is drawn after (`logger.SAID_MARK`) is ASCII, as `TRACEBACK_MARK` is, so it
    reaches the runner as written whatever encoding the job's locale gives its standard error: a
    child whose locale is ASCII (``LC_ALL=C`` with Python's UTF-8 mode and locale coercion off; Windows'
    cp950, cp936, cp932 and cp949, which a guide's target environment has, lack U+00A6 too) still has
    its traceback kept out of the tail, so the job's record, status and the build form's "Not built"
    line read the class words, never Python's text. At 5d72071d the mark was "¦ ", which such a
    stderr writes as "\\xa6 ", so the tail kept the traceback ("PermissionError: [Errno 13] …")
    before the job's words, where ba21901c had said "An unexpected error … Ref: PermissionError"."""
    from src.utils import logger as job_logger

    words = ("The gene annotation file (genes_to_phenotype.txt) cannot be read (permission to read it "
             "is denied). Ask the administrator to check the file's permissions, then try again. "
             "Nothing was written.")
    env = {key: value for key, value in os.environ.items()
           if key not in ("PYTHONIOENCODING", "LANGUAGE") and not key.startswith("LC_")}
    env.update(LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    done = subprocess.run([sys.executable, "-c", _SAID_CHILD, words], cwd=str(REPO), env=env,
                          capture_output=True, text=True, errors="replace", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().lower() in ("ascii", "ansi_x3.4-1968", "us-ascii"), done.stdout
    lines = done.stderr.splitlines()
    assert any("SYSTEM_TEXT" in line for line in lines), "the service log keeps the cause"
    job = "build-20261221-000000-abcdef"
    tail = tm.OutputTail(job)
    kept = [k for line in ["Loading ontologies...", *lines] for k in tail.feed(line)] + tail.close()
    # Fix round 5 (F5, 2026-12-21): the said record's line is kept out too (it named the path).
    assert kept == ["Loading ontologies...", words], kept
    assert lines[0].startswith(job_logger.SAID_MARK) and "/srv/store" not in " ".join(kept)
    assert not any(part in " ".join(kept) for part in ("SYSTEM_TEXT", "Errno", "Traceback",
                                                       "PermissionError", "unexpected"))
    for mark in (job_logger.SAID_MARK, job_logger.TRACEBACK_MARK):
        for codec in ("ascii", "cp950", "cp936", "cp932", "cp949", "cp1252"):
            assert mark.encode(codec).decode(codec) == mark, (mark, codec)

def test_every_job_script_sets_its_logging_up_as_a_job_script():
    """Each script the runner starts (`JOB_TYPES`) sets its logging up with
    `logger.job_logging`, so a traceback it logs is drawn after its mark and its tail
    knows where it ends (LR2G-TAIL-1); none calls ``logging.basicConfig`` itself."""
    for kind in tm.JOB_TYPES.values():
        text = (tm.PROJECT_ROOT / kind.script).read_text(encoding="utf-8")
        assert "job_logging(" in text and "logging.basicConfig(" not in text, kind.script


# --------------------------------------------------------------------------- A10
@POSIX
def test_stop_service_and_restart_refuse_while_a_data_job_runs(probe, monkeypatch):
    """A10, C4: Restart Backend and Stop service refuse while a data job
    runs, naming it; it used to be invisible to them. The Settings page says
    the same beside its buttons."""
    import src.api.services.backend_control as bc
    import src.webui.components.runtime_settings as rs

    monkeypatch.setattr(bc, "training_manager", probe)
    started = start_probe(probe, "sleep")
    wait_ready(probe)
    scheduled = []
    assert bc.is_training_active() is True
    assert bc.restart_backend(_scheduler=scheduled.append) == {
        "success": False, "error": "A probe data job is running — restart is locked."}
    assert bc.stop_backend(_scheduler=scheduled.append) == {
        "success": False, "error": "A probe data job is running — Stop service is locked."}
    assert scheduled == [] and probe.close_if_idle() is False
    assert rs._restart_busy_words() == ("Restart and Stop service are off while a probe data job "
                                        "runs.")
    probe.cancel_job(started["job_id"])
    assert bc.is_training_active() is False and probe.close_if_idle() is True


@POSIX
def test_the_shutdown_stops_both_slots_in_parallel_and_leaves_no_process(probe, monkeypatch,
                                                                        tmp_path):
    """A10, C4: real short processes in both slots, each ignoring SIGINT, so
    each stop waits its grace before SIGTERM. The shutdown's stop
    (`src.api.main`'s, through `end_running_jobs`) ends both within one
    escalation, not one after the other, and no process of either group is
    left."""
    import src.api.main as api

    monkeypatch.setattr(tm, "training_manager", probe)
    grace = 2.0
    monkeypatch.setattr(tm, "STOP_GRACE_SECONDS", grace)
    stubborn = ("import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "print('READY', flush=True)\ntime.sleep(600)\n")
    with probe._lock:
        gpu, error = probe._spawn_locked(tm.JOB_TYPES["training"],
                                         [sys.executable, "-c", stubborn], inputs={})
    assert gpu is not None, error
    staging = tmp_path / "sources" / ".incoming"
    job_id = probe.new_job_id(KIND)
    data = start_probe(probe, "ignore-sigint", staging=[staging / job_id], job_id=job_id)
    assert data["success"], data
    wait_ready(probe)
    deadline = time.monotonic() + 30
    while "READY" not in gpu.tail() and time.monotonic() < deadline:
        time.sleep(0.02)
    groups = [gpu.group, probe._last[KIND].group]
    assert all(groups) and all(group_members(group) for group in groups)

    began = time.monotonic()
    api._stop_the_running_jobs()
    took = time.monotonic() - began
    assert took < 2 * grace, f"{took:.1f} s: the two stops ran one after the other"
    assert took < tm.END_ACTIVE_JOB_SECONDS
    assert gpu.status == "stopped" and probe._last[KIND].status == "cancelled"
    assert gpu.stop_signal == "SIGTERM" == probe._last[KIND].stop_signal
    assert [group_members(group) for group in groups] == [[], []]
    assert not (staging / job_id).exists(), "the cancelled job's staging is removed"
    refused = probe.start_training(base_start(tmp_path / "ws"))
    assert refused["error"] == "The backend is stopping; nothing was started."
    assert start_probe(probe, "sleep")["error"] == "The backend is stopping; nothing was started."


def test_nothing_to_end_when_no_slot_holds_a_job():
    manager = tm.TrainingManager()
    assert manager.end_running_jobs() == [] and manager.close() == []


# --------------------------------------------------------------------------- projections
#: The keys existing clients read, as they were at f5f7f28.
STATUS_KEYS = {"status", "job_id", "pid", "start_time", "end_time", "elapsed_seconds",
               "exit_code", "error_message", "config", "run_dir", "finetune", "gpu"}
TEST_STATUS_KEYS = {"status", "job_id", "pid", "start_time", "end_time", "elapsed_seconds",
                    "exit_code", "error_message", "inputs", "outcome", "exit_meaning", "gpu"}


@POSIX
def test_the_projections_keep_their_shapes_and_read_the_gpu_slot(probe, monkeypatch):
    """`get_status`, `get_test_status`, the training status route and
    `get_log` give the keys they gave, and a running data job shows in none
    of them (the GPU slot and `_last` only)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes.training import router
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    started = start_probe(probe, "sleep")
    wait_ready(probe)
    status, test_status = probe.get_status(), probe.get_test_status()
    assert set(status) == STATUS_KEYS and set(test_status) == TEST_STATUS_KEYS
    assert status["status"] == "idle" and status["gpu"]["busy"] is False
    assert set(probe.get_log("training")) == {"job_type", "job_id", "lines"}

    monkeypatch.setattr("src.api.routes.training.training_manager", probe)
    operator_mode(monkeypatch)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    answer = TestClient(app, base_url=OPERATOR_BASE_URL).get("/api/v1/training/status")
    assert answer.status_code == 200
    assert answer.json()["status"] == "idle" and answer.json()["gpu"]["busy"] is False
    probe.cancel_job(started["job_id"])


def test_a_job_id_is_one_form_for_every_type():
    manager = tm.TrainingManager()
    for kind in ("training", "test"):
        job_id = manager.new_job_id(kind)
        assert tm._job_id_kind(job_id) == kind
    with pytest.raises(ValueError, match="not a job type"):
        manager.new_job_id("nonsense")


def test_the_gpu_slot_has_no_second_name():
    """A22 audit (2026-11-30): ``TrainingManager._active``, a read of the GPU slot kept
    after its readers moved to `_slots`, had no reader left: a dead alias the round's
    retirement rules exclude. The slot is read by one name."""
    assert not hasattr(tm.TrainingManager, "_active")
    assert not hasattr(tm.TrainingManager(), "_active")


# --------------------------------------------------------------------------- one reading
def _apply_a_source_url(url: str) -> None:
    """A change of the saved settings applied through the one writer, as an
    Apply makes it (a source URL waits for nothing, so it is applied at once)."""
    from src.config.deployment_settings import KEY_SOURCE_URLS
    from src.utils import settings_store

    assert settings_store.save({KEY_SOURCE_URLS: {"hpo": [url]}}).saved
    assert KEY_SOURCE_URLS in settings_store.apply_saved(keys=[KEY_SOURCE_URLS]).applied_keys


def test_every_start_refuses_a_reading_an_apply_replaced_before_anything(
        probe, monkeypatch, tmp_path, test_inputs):
    """The review of `88bbccd` (DS-R2, 2026-12-01): a start resolved from one
    reading of the saved settings (`deployment_settings.one_reading`) is
    refused under the runner's lock when an Apply has replaced that reading
    since, for a data job and a GPU job alike, before a slot is taken, a
    record or a directory made, or a process started; the reading is marked
    for the start to be resolved again. Outside a reading, nothing is asked."""
    from src.config import deployment_settings

    _apply_a_source_url("https://one.example/hp.obo")
    spawned = []
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: spawned.append(a) or 1 / 0)
    for start in (lambda: start_probe(probe, "sleep"),
                  lambda: probe.start_training(base_start(tmp_path / "ws")),
                  lambda: probe.start_test(test_inputs)):
        with deployment_settings.one_reading() as held:
            _apply_a_source_url(f"https://{len(spawned)}{id(start)}.example/hp.obo")
            answer = start()
        assert answer["success"] is False and answer["error"] == tm.SETTINGS_APPLIED_MEANWHILE
        assert held.superseded
    assert spawned == [] and all(job is None for job in probe._slots.values())

    with deployment_settings.one_reading() as held:
        assert held.in_effect() and not held.superseded


@POSIX
def test_a_start_from_one_reading_is_resolved_again_after_an_apply(probe, monkeypatch):
    """`start_from_one_reading`: the start's own resolution runs again from a
    new reading once the runner refused the one an Apply replaced, and the job
    then records what it was started with: the value applied, read once."""
    from src.config import deployment_settings
    from src.config.deployment_settings import KEY_SOURCE_URLS

    _apply_a_source_url("https://one.example/hp.obo")
    seen = []

    def start():
        urls = deployment_settings.read_saved().applied[KEY_SOURCE_URLS]["hpo"]
        seen.append(urls)
        if len(seen) == 1:
            _apply_a_source_url("https://two.example/hp.obo")
        assert deployment_settings.read_saved().applied[KEY_SOURCE_URLS]["hpo"] == urls
        return start_probe(probe, "publish", inputs={"urls": list(urls)})

    started = tm.start_from_one_reading(start)

    assert started["success"], started
    assert seen == [("https://one.example/hp.obo",), ("https://two.example/hp.obo",)]
    _ended(probe, KIND)
    assert probe.job_status(started["job_id"])["inputs"] == {
        "urls": ["https://two.example/hp.obo"]}


def test_a_start_whose_every_reading_is_replaced_says_so_and_starts_nothing(probe, monkeypatch):
    """The review of `88bbccd` (JS-4, 2026-12-01): `start_from_one_reading` when an Apply
    replaces every reading before its start reaches the runner: each of the
    `READING_ATTEMPTS` readings is resolved, refused under the lock and resolved again from a
    new one; after the last, the runner's refusal is the answer
    (`SETTINGS_APPLIED_MEANWHILE`, in the words a page shows once), and nothing was started."""
    from src.config import deployment_settings
    from src.config.deployment_settings import KEY_SOURCE_URLS

    _apply_a_source_url("https://one.example/hp.obo")
    seen, spawned = [], []
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: spawned.append(a) or 1 / 0)

    def start():
        seen.append(deployment_settings.read_saved().applied[KEY_SOURCE_URLS]["hpo"])
        _apply_a_source_url(f"https://{len(seen) + 1}.example/hp.obo")
        return start_probe(probe, "publish")

    answer = tm.start_from_one_reading(start)

    assert answer["success"] is False and answer["error"] == tm.SETTINGS_APPLIED_MEANWHILE
    assert seen == [(f"https://{n}.example/hp.obo",) for n in ("one", 2, 3)]
    assert len(seen) == tm.READING_ATTEMPTS
    assert spawned == [] and all(job is None for job in probe._slots.values())
    assert ";" not in tm.SETTINGS_APPLIED_MEANWHILE
    assert tm.SETTINGS_APPLIED_MEANWHILE.endswith("Start it again. Nothing was started.")


# --------------------------------------------------------------------------- packages (F.3)
def test_the_package_jobs_are_data_jobs_named_by_their_nouns(probe, monkeypatch):
    """Both package rows hold the data slot, name their own scripts, and a
    running one is named by its noun in the Restart and Stop refusals."""
    from dataclasses import replace

    import src.api.services.backend_control as bc

    for kind, noun, script in (("package_export", "A package export", "export_package.py"),
                               ("package_import", "A package import", "import_package.py")):
        row = tm.JOB_TYPES[kind]
        assert (row.name, row.noun, row.resource, row.stopped_status) == (
            kind, noun, tm.DATA, "cancelled")
        assert row.script == f"scripts/{script}" and (REPO / row.script).is_file()
        assert tm._job_id_kind(probe.new_job_id(kind)) == kind
    monkeypatch.setattr(bc, "training_manager", probe)
    probe_script = tm.JOB_TYPES[KIND].script
    for kind, noun in (("package_export", "A package export"),
                       ("package_import", "A package import")):
        monkeypatch.setitem(tm.JOB_TYPES, kind, replace(tm.JOB_TYPES[kind], script=probe_script))
        job_id = probe.new_job_id(kind)
        started = probe.start_data_job(kind, job_id=job_id, args=["sleep"], inputs={},
                                       owned_paths=[], folders={})
        assert started["success"], started
        deadline = time.monotonic() + 30
        while "READY" not in probe.get_log(kind)["lines"]:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert bc.restart_backend(_scheduler=lambda *a: None) == {
            "success": False, "error": f"{noun} is running — restart is locked."}
        assert probe.cancel_job(job_id)["status"] == "cancelled"


def test_writing_run_dirs_names_the_run_a_training_writes_now(monkeypatch, tmp_path):
    """B.3: the resolved run directory of the GPU slot's training while it
    runs, and nothing once it has ended or when a test run holds the slot."""
    training = FakeProcess(pid=4343)
    fake_gpu_jobs(monkeypatch, training)
    manager = tm.TrainingManager()
    assert manager.writing_run_dirs() == ()
    started = manager.start_training(base_start(tmp_path / "ws"))
    assert started["success"], started
    run_dir = Path(started["run_dir"])
    assert manager.writing_run_dirs() == (run_dir.resolve(),)
    training.finish(0)
    _ended(manager, "training")
    assert manager.writing_run_dirs() == ()


def test_remove_leftovers_removes_only_ended_jobs_owned_paths_the_rule_admits(tmp_path):
    """B.1 step 3, C.5: an export's staging left on a drive pulled while it
    ran is removed once the drive is back, by the one removal rule against
    the job's own record; a job still open, here or elsewhere, keeps its
    paths, and a path the rule does not admit is left."""
    import os

    manager = tm.TrainingManager()
    assert manager.remove_leftovers("package_export") == 0  # no records kept
    records = tmp_path / "records"
    manager.open_records(records)
    drive = tmp_path / "drive" / ".incoming"

    def record(status, *, owned=None, pid=None):
        job_id = manager.new_job_id("package_export")
        path = drive / job_id
        path.mkdir(parents=True)
        (path / "kg.json").write_text("half")
        tm._write_record(tm._record_path(records, job_id), {
            "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": "package_export",
            "resource": tm.DATA, "owner_pid": pid or os.getpid(),
            "owner_identity": tm._process_identity(pid or os.getpid()), "pid": None,
            "started": "2026-12-01T00:00:00Z", "inputs": {}, "status": status,
            "owned_paths": [str(owned or path)]})
        time.sleep(1.1)  # job ids carry the second they were made
        return path

    ended = record("failed")
    running = record("running")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    refused = record("cancelled", owned=outside)
    assert manager.remove_leftovers("package_export") == 1
    assert not ended.exists()
    assert running.exists() and outside.exists() and refused.exists()
    assert manager.remove_leftovers("package_export") == 0
    with pytest.raises(ValueError, match="not a data job type"):
        manager.remove_leftovers("training")
