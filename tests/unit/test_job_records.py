"""
Data jobs' records: what a restart recovers (INTERFACE_SPEC §2.7, A10)
=====================================================================
Each data job has a record, written before its process is started and closed
at its end, only what a restart needs. At the next start
(`TrainingManager.open_records`) a record a dead service left open reads
``interrupted``, the paths it owned are removed, and nothing is relaunched:
a record in ``starting`` (the just-submitted window), in ``running``, and one
whose progress reached ``published`` (the publishing window, complete). A
live owner's record is left. **Owned paths are removed against the root the
job's own record names**, never the setting as it reads later, so an Apply
between a job's start and its end changes nothing about what is removed.

Module: tests/unit/test_job_records.py
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

import src.api.services.training_manager as tm  # noqa: E402
from src.utils.gpu_lock import WORKSPACES_ROOT_ENV  # noqa: E402
from src.utils.job_progress import PUBLISHED, JobProgress, progress_file  # noqa: E402
from tests.fixtures.job_processes import FakeProcess  # noqa: E402
from tests.unit.test_job_slots import (  # noqa: E402
    KIND,
    NOUN,
    end_probe,
    install_probe,
    start_probe,
    wait_ready,
)

LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc identities")
#: The real class, for the processes a test starts itself while the runner's
#: are refused.
REAL_POPEN = subprocess.Popen


def _job_id(n: int) -> str:
    return f"{KIND}-20261129-07{n:04d}-ab12cd"


def _dead_pid() -> int:
    """A pid that was a process of this test and is gone (reaped)."""
    process = REAL_POPEN([sys.executable, "-c", "pass"])
    process.wait(10)
    return process.pid


def _record(directory: Path, job_id: str, *, status: str, owner_pid: int,
            owner_identity=None, owned=(), inputs=None, started="2026-11-29T07:15:05Z") -> Path:
    path = directory / f"{job_id}.json"
    path.write_text(json.dumps({
        "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": KIND, "resource": tm.DATA,
        "status": status, "owner_pid": owner_pid, "owner_identity": owner_identity,
        "pid": None, "started": started, "ended": None, "exit_code": None,
        "error_message": None, "inputs": inputs or {},
        "owned_paths": [str(p) for p in owned]}))
    return path


def _staged(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "part").write_text("staged")
    return path


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A records directory, a sources folder's `.incoming` and a workspaces
    root, each with what a user or another job keeps there; and no process
    may be started (nothing is relaunched)."""
    install_probe(monkeypatch, tmp_path)
    records = tmp_path / "state" / "jobs" / "instance"
    records.mkdir(parents=True)
    incoming = tmp_path / "sources" / ".incoming"
    incoming.mkdir(parents=True)
    root = tmp_path / "workspaces"
    root.mkdir()
    _staged(root / "demo")                               # a user's workspace
    _staged(incoming / "up-0b1c")                        # what the retired browser receiver left
    monkeypatch.setattr("subprocess.Popen",
                        lambda *a, **k: pytest.fail("a record was relaunched"))
    return records, incoming, root


def test_records_a_dead_service_left_open_read_interrupted_and_lose_their_staging(world):
    """A10: no records existed. Three records a dead owner left: in
    ``starting`` (written before its process was started), in ``running``,
    and one whose progress reached ``published``. Each reads interrupted, its
    staging is removed (its `.incoming/<job_id>` and its `.build-<job_id>`
    in the root its own inputs record), nothing else is touched and nothing
    is started."""
    records, incoming, root = world
    dead = _dead_pid()
    starting, running, published = _job_id(1), _job_id(2), _job_id(3)
    owned = {job: [_staged(incoming / job), _staged(root / f".build-{job}")]
             for job in (starting, running, published)}
    inputs = {"workspaces_root": str(root), "name": "w1"}
    _record(records, starting, status="starting", owner_pid=dead, owned=owned[starting],
            inputs=inputs, started="2026-11-29T07:00:01Z")
    _record(records, running, status="running", owner_pid=dead, owned=owned[running],
            inputs=inputs, started="2026-11-29T07:00:02Z")
    _record(records, published, status="running", owner_pid=dead, owned=owned[published],
            inputs=inputs, started="2026-11-29T07:00:03Z")
    JobProgress(progress_file(records, published)).stage(PUBLISHED)

    manager = tm.TrainingManager()
    assert sorted(manager.open_records(records)) == [starting, running, published]

    for job in (starting, running, published):
        status = manager.job_status(job)
        assert status["status"] == "interrupted" and status["ended"].endswith("Z")
        assert all(not path.exists() for path in owned[job]), job
    assert manager.job_status(starting)["error_message"] == tm.INTERRUPTED
    assert manager.job_status(running)["after_publish"] is False
    assert manager.job_status(published)["after_publish"] is True
    assert manager.job_status(published)["error_message"] == tm.INTERRUPTED_AFTER_PUBLISH
    assert manager.last_job(KIND)["job_id"] == published
    assert (root / "demo" / "part").exists() and (incoming / "up-0b1c" / "part").exists()
    assert manager.cancel_job(running)["error"] == (
        f"A probe data job (job {running}) has already ended (interrupted); nothing was "
        "cancelled.")
    # A second start finds nothing more to recover.
    assert tm.TrainingManager().open_records(records) == []


@LINUX
def test_a_live_owner_s_record_is_left_and_a_reused_pid_is_not_its_owner(world):
    """A record a live service holds (one started by hand beside this one) is
    left as it is, staging and all; this process's own too. A record whose
    owner's pid now names another process (the pid was given to it after a
    reboot) reads interrupted: the pid alone is not its owner."""
    records, incoming, root = world
    sleeper = REAL_POPEN([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        live, reused, mine = _job_id(1), _job_id(2), _job_id(3)
        owned = {job: [_staged(incoming / job)] for job in (live, reused, mine)}
        _record(records, live, status="running", owner_pid=sleeper.pid,
                owner_identity=tm._process_identity(sleeper.pid), owned=owned[live])
        _record(records, reused, status="running", owner_pid=sleeper.pid,
                owner_identity="another-boot/12345", owned=owned[reused])
        _record(records, mine, status="running", owner_pid=os.getpid(),
                owner_identity=tm._process_identity(os.getpid()), owned=owned[mine])

        manager = tm.TrainingManager()
        assert manager.open_records(records) == [reused]
        assert manager.job_status(live)["status"] == "running" and owned[live][0].exists()
        assert manager.job_status(mine)["status"] == "running" and owned[mine][0].exists()
        assert not owned[reused][0].exists()
        assert manager.cancel_job(live)["error"] == (
            f"Job {live} is not run by this service (its record names another); nothing was "
            "cancelled.")
    finally:
        sleeper.kill()
        sleeper.wait(10)


def test_an_owned_path_outside_the_rule_is_never_removed(world):
    """The removal rule judges a record read from the disk too: a path whose
    name lacks the job id, or that lies neither in an `.incoming` directory
    nor directly in the root the record names, is left."""
    records, incoming, root = world
    job = _job_id(4)
    elsewhere = _staged(root.parent / "elsewhere" / f".build-{job}")
    unnamed = _staged(incoming / "someone-elses")
    nested = _staged(root / "demo" / f".build-{job}")
    _record(records, job, status="running", owner_pid=_dead_pid(),
            owned=[elsewhere, unnamed, nested], inputs={"workspaces_root": str(root)})
    assert tm.TrainingManager().open_records(records) == [job]
    assert elsewhere.exists() and unnamed.exists() and nested.exists()


def test_records_are_kept_for_the_newest_fifty_of_each_type(world):
    records, incoming, root = world
    dead = _dead_pid()
    for n in range(55):
        _record(records, _job_id(n), status="completed", owner_pid=dead,
                started=f"2026-11-29T07:{n // 60:02d}:{n % 60:02d}Z")
    _record(records, _job_id(99), status="running", owner_pid=os.getpid(),
            owner_identity=tm._process_identity(os.getpid()), started="2026-01-01T00:00:00Z")
    tm.TrainingManager().open_records(records)
    kept = sorted(p.name for p in records.glob("*.json"))
    assert len(kept) == 51 and f"{_job_id(99)}.json" in kept, "an open record is never removed"
    assert f"{_job_id(0)}.json" not in kept and f"{_job_id(54)}.json" in kept


def test_a_record_or_progress_holding_text_that_is_not_text_never_reaches_an_answer(world):
    """Review fix DS-R1 at the job's display boundary: a record and a progress
    file are read from disk and carried whole by `job_status` and `last_job` to
    the page that shows the job. JSON's escapes let either hold a lone
    surrogate (a hand edit: this service writes neither with one), which no
    answer can encode; one in a build's error message or an item's reason
    made Workspaces' build view and the Sources view fail at every drawing.
    Such a file is read as none (the one plain-data rule): the record is not
    a job, the progress no progress. Valid text of every script is kept."""
    routes = pytest.importorskip("gradio.routes")
    records, _incoming, _root = world
    dead = _dead_pid()
    older, odd_record, odd_progress = _job_id(1), _job_id(2), _job_id(3)
    _record(records, older, status="failed", owner_pid=dead, started="2026-11-29T07:00:01Z",
            inputs={"name": "工作區 🧬"})
    bad = _record(records, odd_record, status="failed", owner_pid=dead,
                  started="2026-11-29T07:00:02Z")
    doc = json.loads(bad.read_text())
    doc["error_message"] = "Process exited with code 1\n\n--- Last output ---\nbad\ud800"
    bad.write_text(json.dumps(doc))  # ASCII escapes, as a hand edit leaves them
    _record(records, odd_progress, status="failed", owner_pid=dead,
            started="2026-11-29T07:00:03Z")
    progress = progress_file(records, odd_progress)
    JobProgress(progress).item("mondo", "format_ok", reason="Received 1 kB; it is bad.")
    doc = json.loads(progress.read_text())
    doc["items"]["mondo"]["reason"] = "Received 1 kB; bad\ud800."
    progress.write_text(json.dumps(doc))

    manager = tm.TrainingManager()
    manager.open_records(records)
    assert manager.job_status(odd_record) is None, "a record that is not plain data is no job"
    status = manager.job_status(odd_progress)
    assert status is not None and status["progress"] is None
    last = manager.last_job(KIND)
    assert last["job_id"] == odd_progress
    for answer in (last, status, manager.job_status(older)):
        routes.ORJSONResponse({"data": [answer]})
    assert manager.job_status(older)["inputs"] == {"name": "工作區 🧬"}


# --------------------------------------------------------------------------- one job's record
@pytest.fixture
def runner(monkeypatch, tmp_path):
    install_probe(monkeypatch, tmp_path)
    manager = tm.TrainingManager()
    records = tmp_path / "state" / "jobs" / "instance"
    assert manager.open_records(records) == []
    yield manager, records
    end_probe(manager)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
def test_a_job_s_record_is_written_before_its_process_and_closed_at_its_end(runner, tmp_path):
    """The record exists, as ``starting``, before the process is started, so
    a service that dies in between leaves a record a restart reads; it then
    says the pid, and at the end how the job ended. Mode 0600; its inputs as
    plain data."""
    manager, records = runner
    job_id = manager.new_job_id(KIND)
    record = records / f"{job_id}.json"
    seen = {}
    real = REAL_POPEN

    def popen(argv, **kwargs):
        seen["at_spawn"] = json.loads(record.read_text())
        return real(argv, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("subprocess.Popen", popen)
        started = start_probe(manager, "publish", inputs={"form": {"name": "w1"}},
                              job_id=job_id)
    assert started["success"], started
    assert seen["at_spawn"]["status"] == "starting" and seen["at_spawn"]["pid"] is None
    assert seen["at_spawn"]["owner_pid"] == os.getpid()
    assert manager._last[KIND].done.wait(30)
    closed = json.loads(record.read_text())
    assert closed["status"] == "completed" and closed["exit_code"] == 0
    assert closed["pid"] == manager._last[KIND].process.pid
    assert closed["inputs"] == {"form": {"name": "w1"}} and closed["ended"].endswith("Z")
    assert stat.S_IMODE(record.stat().st_mode) == 0o600
    status = manager.job_status(job_id)
    assert status["after_publish"] is True and status["progress"]["stage"] == PUBLISHED
    assert progress_file(records, job_id).exists(), "the progress file stays beside its record"

    # After a restart: memory is empty, and the newest record answers.
    after = tm.TrainingManager()
    after.open_records(records)
    assert after.last_job(KIND)["job_id"] == job_id
    assert after.last_job(KIND)["status"] == "completed"
    assert set(after.job_status(job_id)) == {
        "job_id", "kind", "noun", "resource", "status", "started", "ended", "elapsed_seconds",
        "exit_code", "error_message", "inputs", "progress", "after_publish"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
def test_owned_paths_go_by_the_root_the_job_recorded_not_the_setting_now(runner, monkeypatch,
                                                                        tmp_path):
    """A10: a build started against workspaces root A owns `A/.build-<id>`.
    An Apply moves the setting to root B while it runs (B holding a
    directory of the same name). The job fails: `A/.build-<id>` is removed,
    and B's is untouched, both at the job's own end and at a restart's
    recovery."""
    manager, records = runner
    root_a, root_b = tmp_path / "root-a", tmp_path / "root-b"
    root_a.mkdir()
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(root_a))
    job_id = manager.new_job_id(KIND)
    staging = root_a / f".build-{job_id}"
    started = start_probe(manager, "sleep", staging=[staging], job_id=job_id,
                          inputs={"workspaces_root": str(root_a)})
    assert started["success"], started
    wait_ready(manager)
    assert (staging / "part").exists()
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(root_b))     # the Apply, mid-job
    lookalike = _staged(root_b / f".build-{job_id}")
    assert manager.cancel_job(job_id)["status"] == "cancelled"
    assert not staging.exists() and (lookalike / "part").exists()

    # The same rule after a restart: the record names root A.
    dead_job = _job_id(7)
    left = _staged(root_a / f".build-{dead_job}")
    other = _staged(root_b / f".build-{dead_job}")
    _record(records, dead_job, status="running", owner_pid=_dead_pid(), owned=[left],
            inputs={"workspaces_root": str(root_a)})
    assert tm.TrainingManager().open_records(records) == [dead_job]
    assert not left.exists() and other.exists()


def test_a_completed_job_s_paths_are_its_own_business(runner, tmp_path):
    """Only an end other than completed removes what a job owned: a completed
    build has published its staging under its name (and a completed download
    cleaned its own)."""
    manager, _records = runner
    incoming = tmp_path / "sources" / ".incoming"
    job_id = manager.new_job_id(KIND)
    started = start_probe(manager, "publish", staging=[incoming / job_id], job_id=job_id)
    assert started["success"], started
    assert manager._last[KIND].done.wait(30)
    assert manager.job_status(job_id)["status"] == "completed"
    assert (incoming / job_id / "part").exists()

    failed_id = manager.new_job_id(KIND)
    assert start_probe(manager, "fail", staging=[incoming / failed_id], job_id=failed_id)["success"]
    assert manager._last[KIND].done.wait(30)
    status = manager.job_status(failed_id)
    assert status["status"] == "failed" and "refused: the probe says no" in status["error_message"]
    assert not (incoming / failed_id).exists()


@pytest.mark.parametrize("change, words", [
    ({"kind": "training"}, "'training' is not a data job type."),
    ({"job_id": "probe-not-an-id"}, "is not a job id for a probe job"),
    ({"args": ["sleep", "--job-id", "x"]}, "carry --job-id or --progress-file"),
    ({"inputs": {"bad": float("nan")}}, "The job's inputs are not plain data"),
    ({"owned": "outside"}, "lies neither in a .incoming directory nor directly in"),
    ({"owned": "unnamed"}, "does not carry the job id"),
])
def test_a_data_start_that_breaks_a_rule_starts_nothing(runner, tmp_path, monkeypatch, change,
                                                        words):
    manager, records = runner
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    job_id = change.get("job_id") or manager.new_job_id(KIND)
    owned = {"outside": [tmp_path / "elsewhere" / f".build-{job_id}"],
             "unnamed": [tmp_path / ".incoming" / "staging"]}.get(change.get("owned"), [])
    result = manager.start_data_job(change.get("kind", KIND), job_id=job_id,
                                    args=change.get("args", ["sleep"]),
                                    inputs=change.get("inputs", {}), owned_paths=owned,
                                    folders=change.get("folders", {}))
    assert result["success"] is False and words in result["error"], result
    assert result["error"].endswith("Nothing was started.") and result["status"] == "idle"
    assert list(records.glob("*.json")) == [], "a refused start writes no record"


#: N3 (BACKLOG 122): each errno a test injects, by its class, as a refusal says it, by the
#: operation the system refused ("write", "create").
N3_CLASS = {"EMFILE": "open_files", "ENFILE": "open_files", "EIO": "other",
            "EACCES": "permission", "EPERM": "permission"}
N3_STEP = {"open_files": "check the open-file limit",
           "other": "check the service log for the cause",
           "permission": "check the file's permissions"}


def _n3_words(errno_name: str, verb: str) -> tuple:
    refused = N3_CLASS[errno_name]
    words = {"open_files": "the server has too many open files",
             "other": f"the system could not {verb} it",
             "permission": f"permission to {verb} it is denied"}[refused]
    return words, f"Ask the administrator to {N3_STEP[refused]}, then try again."


def _logged_once(caplog, marker: str) -> bool:
    """The refused operation's exception is in the service log once, where it was caught."""
    return len([record for record in caplog.records
                if record.exc_info and marker in str(record.exc_info[1])]) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_data_job_whose_record_the_system_refuses_says_its_class_then_goes(
        runner, monkeypatch, caplog, errno_name):
    """**N3, a record write** (BACKLOG 122; Codex's R9 review of 2026-12-20; the probe of
    wt/s7, N3, probe2_data.json): a data job's record is written before its process starts,
    and one the system refused said "A package export could not be recorded ([Errno 24] Too
    many open files: '<the records' path>/.<job>.json.<…>.tmp'), so a restart could not
    recover it. Nothing was started." in the start's answer, which Datasets' Get, a
    workspace build and a package's export or import show. It says the class in our words
    for a write and the next step, never the system's text or the records' path; the service
    log has the record's file and the exception; the next start writes its record and runs."""
    import errno
    import logging

    manager, records = runner
    marker = f"N3_SYNTHETIC_RECORD_{errno_name}"
    code = getattr(errno, errno_name)
    real = tm.write_json_atomic
    armed = {"on": True}

    def refused(path, data, **kwargs):
        if armed["on"] and Path(path).parent == records:
            raise OSError(code, marker, str(Path(path).with_name(f".{Path(path).name}.n3.tmp")))
        return real(path, data, **kwargs)

    monkeypatch.setattr(tm, "write_json_atomic", refused)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    job_id = manager.new_job_id(KIND)
    with caplog.at_level(logging.WARNING):
        reply = start_probe(manager, "publish", job_id=job_id)
    said = json.dumps({"reply": reply, "job": manager.job_status(job_id),
                       "last": manager.last_job(KIND)}, default=str)
    assert [text for text in (marker, "Errno", "OSError", str(records)) if text in said] == []
    words, step = _n3_words(errno_name, "write")
    assert (reply["success"], reply["status"], reply["error"]) == (False, "idle", (
        f"{NOUN} could not be recorded ({words}), so a restart could not recover it. {step} "
        "Nothing was started."))
    assert list(records.glob("*.json")) == [] and manager.job_status(job_id) is None
    assert marker in caplog.text and str(records) in caplog.text
    assert _logged_once(caplog, marker)
    armed["on"] = False
    monkeypatch.setattr("subprocess.Popen", REAL_POPEN)
    again = start_probe(manager, "publish")
    assert again["success"], again
    assert manager._last[KIND].done.wait(30)
    assert manager.job_status(again["job_id"])["status"] == "completed"


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="RLIMIT_NOFILE, /proc/self/fd")
def test_a_data_job_with_no_descriptor_free_says_the_open_file_words_then_goes(runner, caplog):
    """N3, a record write, by real exhaustion (BACKLOG 122; the probe of wt/s7, N3, k=0): with
    no descriptor free a data job's start failed first at writing its record and said the
    system's text with the records' path. It says the open-file words and the next step, the
    service log has the cause, and once descriptors are free again the next start runs."""
    import errno
    import logging

    from tests.fixtures.refused_reads import NoFreeDescriptors

    manager, records = runner
    warm = start_probe(manager, "publish")
    assert warm["success"], warm
    assert manager._last[KIND].done.wait(30)
    before = sorted(records.glob("*.json"))
    reply = None
    with caplog.at_level(logging.WARNING):
        with NoFreeDescriptors():
            reply = start_probe(manager, "publish")
    assert [text for text in ("Errno", "OSError", os.strerror(errno.EMFILE), str(records))
            if text in json.dumps(reply)] == []
    assert (reply["success"], reply["error"]) == (False, (
        f"{NOUN} could not be recorded (the server has too many open files), so a restart "
        "could not recover it. Ask the administrator to check the open-file limit, then try "
        "again. Nothing was started."))
    assert os.strerror(errno.EMFILE) in caplog.text and str(records) in caplog.text
    assert sorted(records.glob("*.json")) == before
    again = start_probe(manager, "publish")
    assert again["success"], again
    assert manager._last[KIND].done.wait(30)
    assert manager.job_status(again["job_id"])["status"] == "completed"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_data_job_s_progress_folder_the_system_refuses_says_its_class_then_goes(
        monkeypatch, tmp_path, caplog, errno_name):
    """**N3, K00's §7 item 8, the first point** (training_manager.py:2701-2703 at
    `768e217f`): a data job run without records makes a folder of its own for its progress,
    and one the system refused said "A directory for the job's progress could not be made
    (<the system's text>). Nothing was started." It reaches a user: the service runs data
    jobs without records when its startup cannot open them (`src.api.main._open_job_records`
    logs that and calls `open_records(None)`), and the start's answer is what Datasets' Get,
    a workspace build and a package's export or import show the operator. It says the class
    in our words and the next step; the service log has the exception; the next start runs."""
    import errno
    import logging
    import tempfile

    install_probe(monkeypatch, tmp_path)
    manager = tm.TrainingManager()
    assert manager.open_records(None) == []          # as `_open_job_records` falls back
    marker = f"N3_SYNTHETIC_PROGRESS_{errno_name}"
    code = getattr(errno, errno_name)
    real = tempfile.mkdtemp
    armed = {"on": True}

    def mkdtemp(*args, **kwargs):
        if armed["on"] and kwargs.get("prefix") == "shepherd-data-job-":
            raise OSError(code, marker, str(tmp_path / "shepherd-data-job-n3"))
        return real(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    try:
        with caplog.at_level(logging.WARNING):
            reply = start_probe(manager, "publish")
        assert [text for text in (marker, "Errno", "OSError", str(tmp_path))
                if text in json.dumps(reply)] == []
        words, step = _n3_words(errno_name, "create")
        assert (reply["success"], reply["error"]) == (False, (
            f"A directory for the job's progress could not be made ({words}). {step} "
            "Nothing was started."))
        assert marker in caplog.text and _logged_once(caplog, marker)
        armed["on"] = False
        again = start_probe(manager, "publish")
        assert again["success"], again
        assert manager._last[KIND].done.wait(30)
        assert manager._last[KIND].status == "completed"
    finally:
        end_probe(manager)


def test_a_job_id_is_used_once(runner, monkeypatch):
    """A start under an id a record holds is refused; its answer's status is
    that job's own, as `job_status` reads it (JOBS-R4), not whichever job of
    its type is in memory."""
    manager, records = runner
    job_id = manager.new_job_id(KIND)
    _record(records, job_id, status="completed", owner_pid=_dead_pid())
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: FakeProcess())
    result = start_probe(manager, "sleep", job_id=job_id)
    assert result["success"] is False and "was started before" in result["error"]
    assert result["status"] == manager.job_status(job_id)["status"] == "completed", result


def test_the_service_s_records_directory_is_one_per_configuration(monkeypatch, tmp_path):
    """`state_directory()/jobs/<instance key>`: the key of the repository root
    and the saved settings file, as the launcher's instance lock is named, so
    an A/B slot with its own settings file keeps its own records; none
    without a state directory."""
    from src.config.deployment_settings import ENV_SETTINGS_FILE
    from src.utils.launch_instance import ENV_STATE_DIR, instance_key

    env = {ENV_STATE_DIR: str(tmp_path / "state"), ENV_SETTINGS_FILE: str(tmp_path / "a.json")}
    directory = tm.job_records_directory(env)
    assert directory == tmp_path / "state" / "jobs" / instance_key(tm.PROJECT_ROOT,
                                                                   tmp_path / "a.json")
    other = tm.job_records_directory({**env, ENV_SETTINGS_FILE: str(tmp_path / "b.json")})
    assert other != directory
    assert tm.job_records_directory({}) is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")
def test_the_service_s_startup_opens_its_records_and_recovers_them(monkeypatch, tmp_path):
    """`src.api.main`'s lifespan, after the slots open: the runner keeps its
    records in `job_records_directory()`, and a record a dead service left
    running reads interrupted, its staging removed, before anything is
    served."""
    from fastapi.testclient import TestClient

    import src.api.main as api

    install_probe(monkeypatch, tmp_path)
    manager = tm.TrainingManager()
    monkeypatch.setattr(tm, "training_manager", manager)
    records = tm.job_records_directory()
    records.mkdir(parents=True)
    job = _job_id(8)
    staging = _staged(tmp_path / "sources" / ".incoming" / job)
    _record(records, job, status="running", owner_pid=_dead_pid(), owned=[staging])
    with TestClient(api.app):
        assert manager.job_status(job)["status"] == "interrupted"
        assert not staging.exists()
        assert manager._records == records


def test_a_record_an_older_service_kept_with_a_traceback_is_read_by_the_tail_rule(world):
    """LR-S 三 (the recheck of the integration of LR2, RC-LEAK-2, 2026-12-08): a data job's
    record stays on disk, and one a service wrote before the tail's rule may hold a raw
    traceback in its last output, which reached Datasets' "Not built: …", a package's refusal
    and Sources' Why row as its exception's text (a device, an address, a path). Read back
    (`job_status`), its error message is read by the tail's rule (`stored_output`): the
    traceback, a chain of two, is its one line with this job's id and the last type, the job's
    own lines before and after it stay; a kept window that begins inside a traceback is read
    the same way; a later service's message is unchanged."""
    from src.webui.components import build_form as bf

    records, _incoming, _root = world
    secret = "invalid load key, '<' at 0x7f00dead (device cuda:0) in /srv/secret/x.pt"
    traceback = ["Traceback (most recent call last):",
                 '  File "/srv/secret/scripts/build.py", line 9, in <module>',
                 "    main()",
                 "KeyError: 'graph at /srv/secret/kg.json'", "",
                 "During handling of the above exception, another exception occurred:", "",
                 "Traceback (most recent call last):",
                 '  File "/srv/secret/loader.py", line 3, in load',
                 f"_pickle.UnpicklingError: {secret}"]
    before = "2026-12-01 07:15:00,100 - scripts.probe - INFO - Loading MONDO"
    after = "2026-12-01 07:15:02,300 - scripts.probe - ERROR - Not built: the selection is empty."
    head = "Process exited with code 1"
    whole, cut, later = _job_id(7), _job_id(8), _job_id(9)
    messages = {whole: head + tm.LAST_OUTPUT + "\n".join([before, *traceback, after]),
                cut: head + tm.LAST_OUTPUT + "\n".join(traceback[2:]),
                later: head + tm.LAST_OUTPUT + "\n".join(
                    [before, tm.unexpected_output_line(_job_id(9), "UnpicklingError")])}
    for job, message in messages.items():
        path = _record(records, job, status="failed", owner_pid=_dead_pid())
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, "ended": "2026-12-01T07:15:03Z", "exit_code": 1,
                                    "error_message": message}))
    manager = tm.TrainingManager()
    manager.open_records(records)

    said = manager.job_status(whole)["error_message"]
    assert said == head + tm.LAST_OUTPUT + "\n".join(
        [before, tm.unexpected_output_line(whole, "UnpicklingError"), after]), said
    window = manager.job_status(cut)["error_message"]
    assert window == head + tm.LAST_OUTPUT + tm.unexpected_output_line(cut, "UnpicklingError")
    for text in (said, window, bf.build_reason(window)):
        for leak in ("0x7f00dead", "cuda", "/srv/secret", "invalid load key", "KeyError", "main()",
                     'File "'):
            assert leak not in text, (leak, text)
    assert bf.build_reason(window) == tm.unexpected_output_line(cut, "UnpicklingError")
    assert manager.job_status(later)["error_message"] == messages[later]
