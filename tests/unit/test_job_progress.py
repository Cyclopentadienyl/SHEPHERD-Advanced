"""
A data job's progress, as its child reports it (INTERFACE_SPEC §2.7)
====================================================================
`src.utils.job_progress`: the file a data job's child writes through
`JobProgress` and the runner reads with `read_progress`; and the parent check,
**with a real child whose parent is SIGKILLed** (A10): its next tick, and the
check immediately before its publish, raise `JobOrphaned`, so it removes its
own staging and publishes nothing. Also when the service dies before the
child has built its `JobProgress` (during its imports): the runner names
itself to the child (`OWNER_ENV`), so the child knows the parent it must have.

Module: tests/unit/test_job_progress.py
"""
from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.utils.job_progress import (
    FORMAT,
    OWNER_ENV,
    PUBLISHED,
    JobOrphaned,
    JobProgress,
    progress_file,
    read_progress,
)
from tests.fixtures.job_processes import live, process_stat

REPO = Path(__file__).resolve().parents[2]
JOB_ID = "build-20261129-071505-ab12cd"


# --------------------------------------------------------------------------- the file
def test_the_file_says_the_stage_the_count_and_each_item(tmp_path):
    path = progress_file(tmp_path, JOB_ID)
    assert path.name == f"{JOB_ID}.progress.json"
    progress = JobProgress(path)
    progress.stage("downloading", role="mondo", unit="bytes")
    written = read_progress(path)
    assert written["format"] == FORMAT and written["job_id"] == JOB_ID
    assert (written["stage"], written["role"], written["done"], written["total"],
            written["unit"]) == ("downloading", "mondo", 0, None, "bytes")
    assert written["updated_at"].endswith("Z") and written["items"] == {}

    progress.item("mondo", "format_ok", reason="this is an HTML page, not an ontology",
                  sha256="a" * 64, size_bytes=12)
    progress.stage(PUBLISHED)
    written = read_progress(path)
    assert written["stage"] == PUBLISHED
    assert written["items"] == {"mondo": {"level": "format_ok",
                                          "reason": "this is an HTML page, not an ontology",
                                          "sha256": "a" * 64, "size_bytes": 12}}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # Written whole: never a staging name left beside it.
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_a_count_is_throttled_and_its_last_step_written_at_once(tmp_path):
    path = progress_file(tmp_path, JOB_ID)
    progress = JobProgress(path, min_interval=60.0)
    progress.stage("checking", total=None)
    progress.advance(5)
    assert read_progress(path)["done"] == 0, "a step within min_interval of the stage waits"
    progress.advance(10, total=10)
    written = read_progress(path)
    assert (written["done"], written["total"]) == (10, 10), "the last step is written at once"
    unthrottled = JobProgress(path, min_interval=0.0)
    unthrottled.stage("checking")
    unthrottled.advance(3)
    assert read_progress(path)["done"] == 3


def test_a_cli_run_by_hand_writes_nothing_and_watches_no_parent(tmp_path, monkeypatch):
    progress = JobProgress(None)
    monkeypatch.setattr(os, "getppid", lambda: 1)
    progress.stage("building")
    progress.advance(1, 2)
    progress.item("hpo", "buildable")
    progress.check_parent()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", [b"", b"not json", b"[]", b'{"format": "other/1"}',
                                     b'{"format": "shepherd-job-progress/1", "items": []}',
                                     b'{"format": "shepherd-job-progress/1", "job_id": 7}'])
def test_a_file_that_is_not_one_says_nothing(tmp_path, content):
    path = tmp_path / "x.progress.json"
    path.write_bytes(content)
    assert read_progress(path) is None
    assert read_progress(tmp_path / "absent.progress.json") is None


def test_a_write_that_fails_is_said_and_never_raised(tmp_path, caplog):
    blocked = tmp_path / "file"
    blocked.write_text("")
    progress = JobProgress(blocked / "sub" / f"{JOB_ID}.progress.json")
    progress.stage("building")
    assert "could not be written" in caplog.text


def test_a_changed_parent_raises_job_orphaned_at_every_tick(tmp_path, monkeypatch):
    progress = JobProgress(progress_file(tmp_path, JOB_ID))
    parent = os.getppid()
    monkeypatch.setattr(os, "getppid", lambda: parent + 1)
    for tick in (lambda: progress.stage("building"), lambda: progress.advance(1),
                 lambda: progress.item("hpo", "received"), progress.check_parent):
        with pytest.raises(JobOrphaned):
            tick()
    assert issubclass(JobOrphaned, BaseException) and not issubclass(JobOrphaned, Exception)


def test_published_is_said_by_an_orphaned_child_and_nothing_after_it_is_checked(
        tmp_path, monkeypatch):
    """A child that has published has committed: the stage `PUBLISHED` is
    written whatever became of its service, so the runner reads the job as
    complete (``after_publish``), and the items said after it are written,
    never stopped by `JobOrphaned` (package round, review P3-R1)."""
    path = progress_file(tmp_path, JOB_ID)
    progress = JobProgress(path)
    progress.stage("publishing")
    parent = os.getppid()
    monkeypatch.setattr(os, "getppid", lambda: parent + 1)
    progress.stage(PUBLISHED)
    progress.item("run:gatv2/r", "added")
    progress.advance(1, 1)
    progress.check_parent()
    written = read_progress(path)
    assert written["stage"] == PUBLISHED
    assert written["items"]["run:gatv2/r"]["level"] == "added"


# --------------------------------------------------------------------------- a real orphan
#: The parent: starts the child (its argv after its own) and sleeps until it
#: is killed, printing the child's pid.
PARENT = r'''
import subprocess, sys, time
child = subprocess.Popen([sys.executable, *sys.argv[1:]])
print(child.pid, flush=True)
time.sleep(600)
'''

#: The child, as a data job's child reports: it builds its JobProgress while
#: its parent lives, makes its staging, says READY, and waits for GO. Then,
#: by its mode, it either ticks ("tick") or checks its parent immediately
#: before its publish ("publish"). JobOrphaned, like a cancel, removes the
#: staging; nothing is published.
CHILD = r'''
import os, shutil, sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from src.utils.job_progress import JobOrphaned, JobProgress
mode, work = sys.argv[2], Path(sys.argv[3])
staging, target = work / ".build-x", work / "published"
progress = JobProgress(work / "build-20261129-071505-ab12cd.progress.json")
progress.stage("building", total=2)
staging.mkdir()
(staging / "kg.json").write_text("{}")
(work / "READY").write_text("")
while not (work / "GO").exists():
    time.sleep(0.02)
try:
    if mode == "tick":
        progress.advance(1)
    progress.check_parent()        # immediately before the publish
    os.rename(staging, target)
    progress.stage("published")
    (work / "OUTCOME").write_text("published")
except JobOrphaned as exc:
    shutil.rmtree(staging, ignore_errors=True)
    (work / "OUTCOME").write_text(f"orphaned: {exc}")
    raise SystemExit(3)
'''


def _wait(predicate, seconds=20.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX parents, /proc")
@pytest.mark.parametrize("mode", ["tick", "publish"])
def test_a_real_child_whose_parent_is_killed_publishes_nothing(tmp_path, mode):
    """A10: the service dies (SIGKILL) while its data job's child runs. The
    child is adopted, so its parent changed: its next tick (`advance`), or the
    check it makes immediately before its publish, raises `JobOrphaned`; it
    removes its own staging, and nothing is published."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "parent.py").write_text(PARENT)
    (scripts / "child.py").write_text(CHILD)
    work = tmp_path / "work"
    work.mkdir()
    parent = subprocess.Popen([sys.executable, str(scripts / "parent.py"),
                               str(scripts / "child.py"), str(REPO), mode, str(work)],
                              stdout=subprocess.PIPE, text=True)
    child_pid = None
    try:
        child_pid = int(parent.stdout.readline())
        _wait(lambda: (work / "READY").exists())
        assert (work / ".build-x" / "kg.json").exists()
        parent.send_signal(signal.SIGKILL)
        parent.wait(10)
        (work / "GO").write_text("")
        _wait(lambda: (work / "OUTCOME").exists())
        assert (work / "OUTCOME").read_text().startswith("orphaned: the service that started "
                                                        "this job")
        assert not (work / ".build-x").exists(), "the child removed its own staging"
        assert not (work / "published").exists(), "nothing was published"
        assert read_progress(work / f"{JOB_ID}.progress.json")["stage"] != PUBLISHED
        _wait(lambda: not live(child_pid))
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(10)
        if child_pid is not None and live(child_pid):
            os.kill(child_pid, signal.SIGKILL)



# --------------------------------------------------------------- adopted during its imports
#: The service: a job runner that starts the ``probe`` data job (its script
#: argv[2], given the work folder) through the one data start, prints the
#: child's pid, and sleeps until it is killed.
SERVICE = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
import src.api.services.training_manager as tm
tm.JOB_TYPES["probe"] = tm.JobType("probe", "A probe data job", "No probe data job is running",
                                   sys.argv[2], "cancelled", resource=tm.DATA)
manager = tm.TrainingManager()
job_id = manager.new_job_id("probe")
started = manager.start_data_job("probe", job_id=job_id, args=[sys.argv[3]], inputs={},
                                 owned_paths=[], folders={})
assert started["success"], started
print(manager.running_jobs()[0]["pid"], flush=True)
time.sleep(600)
"""

#: The data job's child, slow to start as a build's is (its imports take
#: about a second before it can build its JobProgress): it says LOADING, and
#: waits for GO before it imports the progress module. Then, as a build does,
#: it makes its staging, checks its parent immediately before its publish,
#: and publishes; JobOrphaned removes the staging instead. Nothing is printed
#: after LOADING (its output pipe dies with the service).
LATE_CHILD = r"""
import os, shutil, sys, time
from pathlib import Path
args = sys.argv[1:]
work, progress_path = Path(args[0]), Path(args[args.index("--progress-file") + 1])
(work / "LOADING").write_text(str(os.getppid()))
while not (work / "GO").exists():          # its imports, while the service dies
    time.sleep(0.02)
sys.path.insert(0, {repo!r})
from src.utils.job_progress import JobOrphaned, JobProgress
progress = JobProgress(progress_path)
staging = work / ".build-x"
try:
    staging.mkdir()                        # made after the service died
    (staging / "kg.json").write_text("{{}}")
    progress.check_parent()                # immediately before the publish
    os.rename(staging, work / "published")
    progress.stage("published")
    (work / "OUTCOME").write_text("published")
except JobOrphaned as exc:
    shutil.rmtree(staging, ignore_errors=True)
    (work / "OUTCOME").write_text(f"orphaned: {{exc}}")
    raise SystemExit(3)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX parents, /proc")
def test_a_child_adopted_before_it_built_its_progress_publishes_nothing(tmp_path):
    """JOBS-R1: the service (a real job runner) is SIGKILLed while its data
    job's child is still in its imports, before it has built its
    JobProgress, so the parent it sees then is already the adopter. The
    runner named itself to the child (`OWNER_ENV`), so the check immediately
    before the publish raises `JobOrphaned`: the staging the child made after
    the service's death is removed, and nothing is published. It used to
    compare against the parent it had when it built its JobProgress, the
    adopter, and published."""
    pytest.importorskip("fastapi")
    scripts, work, tmp = tmp_path / "scripts", tmp_path / "work", tmp_path / "tmp"
    for folder in (scripts, work, tmp):
        folder.mkdir()
    (scripts / "service.py").write_text(SERVICE)
    (scripts / "late_child.py").write_text(LATE_CHILD.format(repo=str(REPO)))
    # The runner's own progress folder (no records) lands in this test's tmp.
    service = subprocess.Popen([sys.executable, str(scripts / "service.py"), str(REPO),
                                str(scripts / "late_child.py"), str(work)],
                               stdout=subprocess.PIPE, text=True, cwd=str(REPO),
                               env={**os.environ, "TMPDIR": str(tmp)})
    child_pid = None
    try:
        child_pid = int(service.stdout.readline())
        _wait(lambda: (work / "LOADING").exists(), 60)
        assert int((work / "LOADING").read_text()) == service.pid
        service.send_signal(signal.SIGKILL)
        service.wait(10)
        _wait(lambda: int(process_stat(child_pid)[1]) != service.pid)  # adopted
        (work / "GO").write_text("")
        _wait(lambda: (work / "OUTCOME").exists())
        assert (work / "OUTCOME").read_text().startswith(
            f"orphaned: the service that started this job (pid {service.pid}) is gone")
        assert not (work / ".build-x").exists(), "the child removed its own staging"
        assert not (work / "published").exists(), "nothing was published"
        _wait(lambda: not live(child_pid))
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(10)
        if child_pid is not None and live(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_the_parent_a_child_must_have_is_the_one_the_runner_named(tmp_path, monkeypatch):
    """The pid in `OWNER_ENV` is the parent `check_parent` holds the child
    to, not the parent it has when it builds its JobProgress; without one
    (a hand run that names a progress file) that parent is."""
    path = progress_file(tmp_path, JOB_ID)
    monkeypatch.setenv(OWNER_ENV, str(os.getppid() + 1))
    with pytest.raises(JobOrphaned, match=rf"\(pid {os.getppid() + 1}\)"):
        JobProgress(path).check_parent()
    for unnamed in ("", "not a pid", "1"):
        monkeypatch.setenv(OWNER_ENV, unnamed)
        JobProgress(path).check_parent()
    monkeypatch.setenv(OWNER_ENV, str(os.getppid()))
    JobProgress(path).check_parent()
