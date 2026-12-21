"""
The GPU lock (M5): one per deployment, held for a job's whole working life.
==========================================================================
Where it is, who holds it, that a busy lock is refused naming its holder, and
that it is released however the holder ends: a normal exit, SIGTERM, SIGKILL.
A program the holder starts does not keep it (close-on-exec). A process forked
without exec shares it: a holder that ends normally releases it for that child
too, and one that exits without releasing leaves it with the child until the
child exits, the message then never naming the dead holder as the holder.
The CLIs take it at the start of `main`, before anything is read, and refuse
with "Nothing was written."; with the lock not configured too (review of
8242b47, P2-4), never running without it. Where it is, is the server settings'
one rule (`server_settings.gpu_lock_location`).

Module: tests/unit/test_gpu_lock.py
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.utils import gpu_lock
from src.utils.gpu_lock import (
    LOCK_FILE_NAME,
    WORKSPACES_ROOT_ENV,
    GpuLock,
    GpuLockBusy,
    GpuLockMisconfigured,
    GpuLockNotConfigured,
    holder_path,
    lock_location,
    lock_state,
    probe,
    take_gpu_lock,
)
from tests.fixtures.job_processes import REPO, start_lock_holder

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="signals and fork are POSIX")

#: The variable that named a lock of its own, beside the workspaces root or
#: instead of it, until the verification of the root-cause round's P24-S1
#: (T2-V1). It is no longer read; the tests that set it show it names nothing.
RETIRED_LOCK_FILE_ENV = "SHEPHERD_GPU_LOCK_FILE"


#: How a refused workspaces root set in the environment is introduced (UI-06).
REFUSED_ROOT = r"The workspaces folder set at start \(Ref: SHEPHERD_WORKSPACES_ROOT\) is refused"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A workspace root named by the setting, which names the lock."""
    root = tmp_path / "workspaces"
    root.mkdir()
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(root))
    return root


def _wait_free(path: Path, seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if probe(path) is None:
            return True
        time.sleep(0.05)
    return False


# --------------------------------------------------------------------------- location
def test_the_lock_is_under_the_workspace_root_whatever_the_workspace(root):
    assert lock_location() == root / LOCK_FILE_NAME


def test_no_setting_but_the_root_names_a_lock(root, tmp_path, monkeypatch):
    """Verification of P24-S1, T2-V1: the workspaces root is the lock's one
    name. `SHEPHERD_GPU_LOCK_FILE` named a lock of its own where no root was
    set, so a service configured that way and a shell given only the root
    (the guide's export) each counted as configured and locked two files. It
    is no longer read: beside the root the lock is the root's, and with no
    root it configures nothing, so the location, the status and the CLIs'
    taker refuse as not configured. Nothing is created at the file it names."""
    from src.config import server_settings

    assert not hasattr(server_settings, "ENV_GPU_LOCK_FILE"), "a second name for the lock"
    other = tmp_path / "locks"
    other.mkdir()
    monkeypatch.setenv(RETIRED_LOCK_FILE_ENV, str(other / "gpu.lock"))
    assert lock_location() == root / LOCK_FILE_NAME
    with take_gpu_lock("training", "train_model.py"):
        assert probe(root / LOCK_FILE_NAME) is not None
    monkeypatch.delenv(WORKSPACES_ROOT_ENV)
    with pytest.raises(GpuLockNotConfigured, match="^No workspaces folder is set"):
        lock_location()
    assert lock_state()["unset"] is True and lock_state()["configured"] is False
    with pytest.raises(GpuLockNotConfigured):
        take_gpu_lock("test", "measure_scorer.py")
    assert list(other.iterdir()) == []


def test_a_refused_root_is_refused_never_replaced(monkeypatch, tmp_path):
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(GpuLockMisconfigured, match=REFUSED_ROOT) as refused:
        lock_location()
    assert not isinstance(refused.value, GpuLockNotConfigured)
    assert lock_state()["unset"] is False


def test_not_configured_is_the_setting_s_own_unset_never_its_words(monkeypatch):
    """Root-cause review, P24-S3: "not set" is told from "set and
    refused" by the setting's structural `unset`, not by comparing its text,
    so rewording the guidance cannot turn a refusal into "not configured" or
    the reverse."""
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "gpu_lock_location", lambda environ=None: (
        server_settings.Setting(WORKSPACES_ROOT_ENV, None, "reworded guidance", unset=True)))
    with pytest.raises(GpuLockNotConfigured, match="reworded guidance"):
        lock_location()
    assert lock_state()["unset"] is True
    monkeypatch.setattr(server_settings, "gpu_lock_location", lambda environ=None: (
        server_settings.Setting(WORKSPACES_ROOT_ENV, None,
                                server_settings.GPU_LOCK_NOT_CONFIGURED)))
    with pytest.raises(GpuLockMisconfigured) as refused:
        lock_location()
    assert not isinstance(refused.value, GpuLockNotConfigured)
    assert lock_state()["unset"] is False


def test_no_root_is_not_configured_and_refused_with_guidance(monkeypatch):
    """Review of 8242b47, P2-4: no location is a refusal, never a run without
    the lock, and it says how to configure one, the same file as the service's."""
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    with pytest.raises(GpuLockNotConfigured) as refused:
        lock_location()
    said = str(refused.value)
    assert said.startswith("No workspaces folder is set, so the GPU lock is not configured")
    # UI-06: where to choose it, in plain words; the variable as its Ref.
    assert "Choose the folder in Settings › Data locations" in said
    assert said.endswith(f"Ref: {WORKSPACES_ROOT_ENV}")
    assert "§4.11" in said and RETIRED_LOCK_FILE_ENV not in said
    assert isinstance(refused.value, GpuLockMisconfigured)
    assert lock_state() == {"configured": False, "path": None, "held_by": None,
                            "holder": None, "holder_alive": None, "problem": said,
                            "unset": True, "refused_by_system": None}


def test_the_location_is_the_server_settings_one_rule(monkeypatch, tmp_path):
    """One reader of the variable: the root the server lists and the root the
    lock is under are one reading, and a value the list refuses is refused
    for the lock too (no strip in one and not the other)."""
    from src.config import server_settings

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(link))
    assert lock_location() == server_settings.workspaces_root().value / LOCK_FILE_NAME
    assert lock_location() == real.resolve() / LOCK_FILE_NAME
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, " " + str(real))
    assert server_settings.workspaces_root().value is None
    with pytest.raises(GpuLockMisconfigured, match=REFUSED_ROOT):
        lock_location()


@pytest.mark.parametrize("value, says", [
    ("relative", "not an absolute path"),
    ("/no/such/root", "does not exist"),
])
def test_a_root_that_cannot_name_a_lock_is_refused_never_defaulted(monkeypatch, value, says):
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, value)
    with pytest.raises(GpuLockMisconfigured, match=says):
        lock_location()
    assert lock_state()["problem"] and not lock_state()["configured"]


def _unsearchable(monkeypatch, below: Path) -> None:
    """`Path.stat`, the stat the directory rule makes
    (`server_settings.is_directory`), as it fails for a path under a directory
    this account may not search: it raises (EACCES) instead of answering.
    Simulated, since the tests may run as root, which the real check does not
    stop."""
    import errno

    real = Path.stat

    def stat(self, *args, **kwargs):
        if str(self).startswith(str(below)):
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)


def test_a_location_that_cannot_be_checked_is_refused_with_its_reason(monkeypatch, tmp_path):
    """Status, start and the CLIs refuse with the reason; nothing raises
    `PermissionError` out of a status poll. *2026-12-21 (K01-P1-3, after the N3
    merge):* the reason is the check's class and its step (`system_refusals`), never
    the system's text ("(PermissionError: Permission denied)" until then)."""
    locked = tmp_path / "locked"
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(locked / "sub"))
    _unsearchable(monkeypatch, locked)
    with pytest.raises(GpuLockMisconfigured, match=r"cannot be checked \(permission to check it is "
                       r"denied\)\. Ask the administrator to check the file's permissions, then "
                       r"try again\.") as refused:
        lock_location()
    assert "Permission denied" not in str(refused.value)
    state = lock_state()
    assert state["configured"] is False and "cannot be checked" in state["problem"]
    with pytest.raises(GpuLockMisconfigured, match="cannot be checked"):
        take_gpu_lock("test", "measure_scorer.py")


def test_a_lock_state_never_raises_an_os_error_from_the_location(monkeypatch):
    def unreadable(environ=None):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(gpu_lock, "lock_location", unreadable)
    assert "cannot be checked" in lock_state()["problem"]


#: A text only the system's exception holds: no status may say it (BACKLOG 117, R2 fix round 2).
SYSTEMS_TEXT = "S7R2_LOCK_SYNTHETIC_5e1d"


@pytest.mark.parametrize("errno_, said, refused_by", [
    ("EMFILE", "because the server has too many open files. Ask the administrator to check the "
               "open-file limit, then try again.", "too_many_open_files"),
    ("ENFILE", "because the server has too many open files. Ask the administrator to check the "
               "open-file limit, then try again.", "too_many_open_files"),
    ("EACCES", "cannot be checked. Ask the administrator to check the service log for the cause, "
               "then try again.", "other"),
], ids=["EMFILE", "ENFILE", "EACCES"])
@pytest.mark.parametrize("step", ["its location", "the lock file"])
def test_a_check_the_system_refuses_says_its_class_never_its_text(root, monkeypatch, caplog,
                                                                  step, errno_, said, refused_by):
    """BACKLOG 117, R2 fix round 2 (N1 of the probe of `3816d3be`): with no descriptor free,
    the lock's own check is the first file a GPU start opens, and an OSError there (or from
    a location check `lock_location` does not wrap) became the problem "the GPU lock <path>
    cannot be checked ([Errno 24] Too many open files: '<path>')", which every start's
    refusal, the status and the GPU chip said, with nothing in the service log. The problem
    says the cause's class and the next step, `refused_by_system` the class for a caller,
    and the exception's text is in the service log only."""
    import errno

    raised = OSError(getattr(errno, errno_), os.strerror(getattr(errno, errno_)),
                     f"/srv/{SYSTEMS_TEXT}/{LOCK_FILE_NAME}")

    def refused(*args, **kwargs):
        raise raised

    monkeypatch.setattr(gpu_lock, "lock_location" if step == "its location" else "_held", refused)
    with caplog.at_level(logging.WARNING, logger=gpu_lock.__name__):
        state = lock_state()
    assert [text for text in (SYSTEMS_TEXT, "Errno", os.strerror(getattr(errno, errno_)))
            if text in json.dumps(state)] == []
    assert SYSTEMS_TEXT in caplog.text, "the system's text is in the service log"
    what = ("the GPU lock's location" if step == "its location"
            else f"the GPU lock {root / LOCK_FILE_NAME}")
    assert state["problem"].startswith(f"{what} cannot be checked")
    assert state["problem"].endswith(said)
    assert state["configured"] is (step == "the lock file") and state["unset"] is False
    assert state["refused_by_system"] == refused_by


@pytest.mark.parametrize("errno_name, refused_by, words, step", [
    ("EMFILE", "too_many_open_files", "the server has too many open files",
     "Ask the administrator to check the open-file limit, then try again."),
    ("ENFILE", "too_many_open_files", "the server has too many open files",
     "Ask the administrator to check the open-file limit, then try again."),
    ("EIO", "other", "the system could not read it",
     "Ask the administrator to check the service log for the cause, then try again."),
    ("EACCES", "permission", "permission to read it is denied",
     "Ask the administrator to check the file's permissions, then try again."),
    ("EPERM", "permission", "permission to read it is denied",
     "Ask the administrator to check the file's permissions, then try again."),
])
def test_a_location_whose_saved_file_the_system_refuses_says_its_class_and_recovers(
        tmp_path, monkeypatch, caplog, errno_name, refused_by, words, step):
    """BACKLOG 120 (the probe of `db264a3a`, N4 and O1; Codex's review of 2026-12-19):
    with the workspaces folder saved in Settings › Data locations, the lock's location
    is read from the saved settings file, and a read the system refused there was the
    lock's problem "The saved settings file <path> cannot be read (OSError: <the
    system's text>): the workspaces folder is not known. Fix it in Settings › Data
    locations. …" with `refused_by_system` None, nothing logged, and the same problem
    at every later read, from the cache. The location's problem says the class and the
    next step for the administrator; a shortage of open files or another cause is the
    system's refusal of the lock's check (`refused_by_system`), so a GPU start says the
    words of a start the server could not make; a permission refusal keeps its own
    words, naming the file to correct. The system's text is in the service log only,
    and the next read, the cause gone, finds the lock."""
    import errno

    from src.config import deployment_settings as ds
    from tests.fixtures.refused_reads import RefusedReads, rewrite

    marker = f"S120_SYNTHETIC_LOCK_{errno_name}"
    root = tmp_path / "workspaces"
    root.mkdir()
    settings = Path(os.environ[ds.ENV_SETTINGS_FILE])
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"format": ds.FORMAT, "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    assert lock_location() == root.resolve() / LOCK_FILE_NAME
    rewrite(settings)                                          # Settings' write: a cold cache
    refused = RefusedReads(monkeypatch, settings, getattr(errno, errno_name), marker)
    with caplog.at_level(logging.WARNING):
        state = lock_state()
    assert [text for text in (marker, "Errno", "OSError", os.strerror(getattr(errno, errno_name)))
            if text in json.dumps(state)] == []
    assert state["problem"] == (
        f"The saved settings file {settings} cannot be read ({words}): the workspaces folder is "
        f"not known. {step} The GPU lock under it cannot be checked either, so every managed GPU "
        "job is refused until the file can be read.")
    assert (state["configured"], state["unset"], state["refused_by_system"]) == (
        False, False, refused_by)
    assert caplog.text.count(marker) == 1, "the system's text is in the service log, once"
    with pytest.raises(GpuLockMisconfigured):
        take_gpu_lock("test", "measure_scorer.py")
    refused.armed = False
    again = lock_state()
    assert (again["configured"], again["problem"]) == (True, None)
    assert again["path"] == str(root.resolve() / LOCK_FILE_NAME)


# --------------------------------------------------------------------------- in one process
def test_a_held_lock_refuses_a_second_taker_naming_the_holder(root):
    path = root / LOCK_FILE_NAME
    with GpuLock(path, job_type="training", command="train_model.py").acquire() as held:
        assert held.held
        with pytest.raises(GpuLockBusy) as refused:
            GpuLock(path, job_type="test", command="measure_scorer.py").acquire()
        message = str(refused.value)
        assert "is held by a training job (train_model.py" in message
        assert f"pid {os.getpid()}" in message
        assert lock_state()["held_by"].startswith("a training job (train_model.py")
    assert probe(path) is None
    GpuLock(path, job_type="test", command="measure_scorer.py").acquire().release()


def test_the_holder_describes_itself_while_it_holds_and_removes_that_on_release(root):
    path = root / LOCK_FILE_NAME
    lock = GpuLock(path, job_type="test", command="measure_scorer.py").acquire()
    record = json.loads(holder_path(path).read_text())
    assert record["job_type"] == "test" and record["command"] == "measure_scorer.py"
    assert record["pid"] == os.getpid() and record["started_at"].endswith("+00:00")
    assert "Descriptive only" in record["note"]
    lock.release()
    assert not holder_path(path).exists()
    lock.release()  # twice is harmless


def test_the_descriptor_is_close_on_exec(root):
    lock = GpuLock(root / LOCK_FILE_NAME, job_type="training", command="x").acquire()
    try:
        assert os.get_inheritable(lock._fd) is False
    finally:
        lock.release()


def test_an_undescribed_holder_gets_a_grace_then_a_refusal_saying_so(root):
    path = root / LOCK_FILE_NAME
    with GpuLock(path, job_type="training", command="x").acquire():
        holder_path(path).unlink()
        started = time.monotonic()
        with pytest.raises(GpuLockBusy, match="has not described itself"):
            GpuLock(path, job_type="test", command="y").acquire(grace=0.3)
        assert time.monotonic() - started >= 0.3


def test_a_busy_lock_is_refused_after_the_grace_never_waited_for(root):
    path = root / LOCK_FILE_NAME
    with GpuLock(path, job_type="training", command="x").acquire():
        started = time.monotonic()
        with pytest.raises(GpuLockBusy, match="is held by a training job"):
            GpuLock(path, job_type="test", command="y").acquire(grace=0.3)
        assert 0.3 <= time.monotonic() - started < 2.0


def test_a_holder_that_lets_go_within_the_grace_is_stepped_over(root):
    """The runner's instant check, or a job's workers just exiting, does not
    refuse a taker."""
    import threading

    path = root / LOCK_FILE_NAME
    brief = GpuLock(path, job_type="training", command="x").acquire()
    threading.Timer(0.2, brief.release).start()
    GpuLock(path, job_type="test", command="y").acquire(grace=2.0).release()


@POSIX
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_child_never_releases_its_parents_lock(root):
    """A forked child shares the open file: an unlock there would free the
    holder's lock. `release` in the child only closes its own descriptor."""
    path = root / LOCK_FILE_NAME
    lock = GpuLock(path, job_type="training", command="x").acquire()
    try:
        pid = os.fork()
        if pid == 0:
            lock.release()
            os._exit(0)
        os.waitpid(pid, 0)
        assert probe(path) is not None, "still held by the parent"
        assert holder_path(path).exists(), "and still described"
    finally:
        lock.release()
    assert probe(path) is None


def test_the_lock_is_the_flock_never_the_description(root):
    """A description left behind (a killed holder's) neither blocks nor names
    anyone while the lock is free; the next holder replaces it."""
    path = root / LOCK_FILE_NAME
    holder_path(path).write_text(json.dumps({"job_type": "training", "pid": 1}))
    assert probe(path) is None
    with GpuLock(path, job_type="test", command="measure_scorer.py").acquire():
        assert json.loads(holder_path(path).read_text())["job_type"] == "test"


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait(10)
    return process.pid


def _dead_description(path: Path) -> None:
    holder_path(path).write_text(json.dumps({
        "job_type": "training", "command": "hold.py", "pid": _dead_pid(),
        "host": gpu_lock.socket.gethostname(), "started_at": "2026-10-20T09:00:00+00:00"}))


@POSIX
def test_a_new_holder_removes_a_killed_holders_description_even_if_it_cannot_write_its_own(
        root, monkeypatch):
    """A refusal never names the killed holder, or claims an inheritance, while
    a new holder that could not describe itself holds the lock."""
    path = root / LOCK_FILE_NAME
    _dead_description(path)

    def unwritable(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(gpu_lock, "publish_bytes", unwritable)
    with GpuLock(path, job_type="test", command="measure_scorer.py").acquire():
        assert not holder_path(path).exists()
        with pytest.raises(GpuLockBusy) as refused:
            GpuLock(path, job_type="test", command="y").acquire(grace=0.1)
    message = str(refused.value)
    assert "a process that has not described itself" in message
    assert "could not write its description" in message
    assert "hold.py" not in message and "training job" not in message


@POSIX
def test_a_description_whose_process_has_exited_never_names_the_holder(root):
    """A killed holder's description the new holder could not remove (an
    account that may not write the directory): the words say the recorded
    holder exited and the lock is held by another process, of either kind."""
    path = root / LOCK_FILE_NAME
    with GpuLock(path, job_type="test", command="measure_scorer.py").acquire():
        _dead_description(path)
        held_by = probe(path)
    assert held_by.startswith("a process other than the one its description names. "
                              "The description names a training job (hold.py, pid ")
    assert held_by.endswith(", which has exited; the lock is held by a process that "
                            "inherited its descriptor, or by a new holder that has not "
                            "described itself (yet, or because it could not)")


def test_probe_creates_nothing(root):
    assert probe(root / LOCK_FILE_NAME) is None
    assert list(root.iterdir()) == []
    assert lock_state() == {"configured": True, "path": str(root / LOCK_FILE_NAME),
                            "held_by": None, "holder": None, "holder_alive": None,
                            "problem": None, "unset": False, "refused_by_system": None}


#: How the not-configured refusal begins.
NOT_CONFIGURED = "No workspaces folder is set, so the GPU lock is not configured"


def test_not_configured_is_refused_never_run_unlocked(monkeypatch, tmp_path, caplog, capsys):
    """Review of 8242b47, P2-4: `take_gpu_lock` never hands back a context
    without the lock, and both CLIs refuse before anything is read or written,
    with the guidance (they used to log a warning and run unlocked)."""
    import scripts.measure_scorer as ms
    import scripts.train_model as tm

    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    _deployment_registry(tmp_path, monkeypatch)
    with pytest.raises(GpuLockNotConfigured, match="the GPU lock is not configured"):
        take_gpu_lock("training", "train_model.py")
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--data-dir", str(tmp_path / "ws")])
    monkeypatch.setattr(tm, "_train_main", lambda args: pytest.fail("ran without the lock"))
    with caplog.at_level(logging.ERROR):
        assert tm.main() == 1
    assert f"train_model: refused: {NOT_CONFIGURED}" in caplog.text
    assert "Nothing was written." in caplog.text
    assert ms._run_as_program(_measure_argv(tmp_path)) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"measure_scorer: refused: {NOT_CONFIGURED}")
    assert err.rstrip().endswith("Nothing was written.")
    assert [p.name for p in tmp_path.iterdir()] == ["registry"], "a refused CLI wrote something"
    assert list((tmp_path / "registry").iterdir()) == [], "a refused CLI wrote something"


def test_git_ignores_the_lock_file_wherever_a_root_in_the_checkout_puts_it():
    """Round 3 of the review fixes, P3-8: the usual root is the checkout's
    `data/workspaces`, where the ignore rules listed extensions, so the lock
    file (which has none) was untracked: `git clean -fd` or `git stash -u`
    deleted it while a job held it, and the next taker made a second lock.
    Asked of git itself, with the paths built from the lock's name: ignored
    under the usual root, under any other root in the checkout, its holder's
    description too, and so is anything else a workspace gains; the
    structure marker stays tracked."""
    import shutil

    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    paths = [f"{root}/{name}" for root in ("data/workspaces", "data/other-root", "srv/ws")
             for name in (LOCK_FILE_NAME, f"{LOCK_FILE_NAME}.json")]
    paths += ["data/workspaces/a-new-kind-of-file", "data/workspaces/ws/runs/r/notes.txt"]
    git = ["git", "-c", "core.excludesFile=", "check-ignore", "--no-index"]
    asked = subprocess.run([*git, "--verbose", "--non-matching", *paths], cwd=REPO,
                           capture_output=True, text=True)
    not_ignored = [line.split("\t", 1)[1] for line in asked.stdout.splitlines()
                   if line.startswith("::")]
    assert asked.returncode == 0 and not_ignored == [], (not_ignored, asked.stderr)
    kept = subprocess.run([*git, "data/workspaces/.gitkeep"], cwd=REPO, capture_output=True)
    assert kept.returncode == 1, "the structure marker is ignored"


def test_every_program_entry_says_a_lock_not_configured_is_refused():
    """Round 3 of the review fixes, P3-5: the refusal above is what each
    program entry that takes the lock says it does, never a run without the
    lock. measure_scorer.py's own docstring still said "With no lock
    configured the log says so and the run goes on" after P2-4 had made it a
    refusal; the lock-free mode is gone from the code's texts too."""
    repo = Path(__file__).resolve().parents[2]
    for name in _lock_takers(repo, "scripts"):
        text = " ".join((repo / name).read_text(encoding="utf-8").split())
        # Since T06 each names where the folder is chosen first, the variable
        # as its Ref (data locations are chosen in Settings since UI-06).
        assert ("not configured (no workspaces folder set, the lock's one name: Settings › "
                f"Data locations; Ref: {WORKSPACES_ROOT_ENV})") in text, \
            f"{name} does not say a lock that is not configured is refused"
        assert "the run goes on" not in text, f"{name} describes a run without the lock"


def _base_run_argv(workspace: Path, settings_dir: Path) -> list:
    """`scripts/train_model.py` on a new base run of `workspace` (the run a new
    start is, K8: TM1, TM12), its settings in a configuration file as the job
    runner gives them (`TrainingManager.start_training`): the demo's base
    sizes (`demo_task_training`), one epoch on the CPU, a run that trains in
    seconds once the lock is free."""
    import yaml

    from scripts.setup_demo import demo_task_training

    config = settings_dir / "base_run.yaml"
    config.write_text(yaml.safe_dump({**demo_task_training()["base"], "learning_stage": "base",
                                      "num_epochs": 1, "device": "cpu"}))
    return [sys.executable, str(REPO / "scripts" / "train_model.py"), "--config", str(config),
            "--data-dir", str(workspace)]


@POSIX
def test_a_shell_without_the_settings_is_refused_while_the_deployment_is_busy(root, tmp_path):
    """The reviewer's counter-example (review of 8242b47, P2-4): the deployment's
    lock is held, and train_model.py is run from a shell that names no lock. It
    used to train a CPU epoch and write a checkpoint beside the busy job; it is
    refused, exit 1, with nothing written. The same shell with the service's
    root takes the same lock and is refused naming the holder."""
    from tests.fixtures.base_workspace import write_base_workspace

    workspace = write_base_workspace(root / "ws")
    env = {k: v for k, v in os.environ.items() if k != WORKSPACES_ROOT_ENV}
    argv = _base_run_argv(workspace, tmp_path)
    with GpuLock(root / LOCK_FILE_NAME, job_type="training", command="existing-job").acquire():
        bare = subprocess.run([*argv, "--run-dir", str(tmp_path / "bare")], env=env, cwd=REPO,
                              capture_output=True, text=True, timeout=300)
        same = subprocess.run([*argv, "--run-dir", str(tmp_path / "same")], cwd=REPO,
                              env={**env, WORKSPACES_ROOT_ENV: str(root)},
                              capture_output=True, text=True, timeout=300)
    assert bare.returncode == 1, bare.stderr[-2000:]
    assert f"train_model: refused: {NOT_CONFIGURED}" in bare.stderr
    assert "Nothing was written." in bare.stderr and not (tmp_path / "bare").exists()
    assert same.returncode == 1, same.stderr[-2000:]
    assert "is held by a training job (existing-job" in same.stderr
    assert not (tmp_path / "same").exists()


@POSIX
def test_the_service_and_a_shell_never_lock_two_files(tmp_path, monkeypatch):
    """Root-cause review, P24-S1, and its verification (T2-V1), across
    processes, through the job runner's own start check (this process as the
    service) and the real train_model.py (a shell). The split: a service
    configured with a lock file of its own, with no workspaces root (D8 does
    not require one, and ``POST /api/v1/training/start`` takes a workspace
    path) or beside one, and a shell given only the root, as the guide's
    export gives it; each counted as configured and they locked two files.

    Now no setting but the root names a lock. The root-less service's runner
    refuses every start as not configured (it used to see its own file free
    and start beside the shell's job), and a service with the root names the
    shell's job, whatever lock file it also sets. With the service's job
    holding the root's lock, a shell with the root, whatever lock file it
    also sets, is refused naming that job, and a shell with only a lock file
    is refused as not configured; nothing is written, and nothing is created
    at the lock file named."""
    from src.api.services.training_manager import JOB_TYPES, TrainingManager
    from tests.fixtures.base_workspace import write_base_workspace

    workspaces = tmp_path / "ws"
    workspaces.mkdir()
    locks = tmp_path / "locks"
    locks.mkdir()
    workspace = write_base_workspace(workspaces / "case")
    base_run = _base_run_argv(workspace, tmp_path)
    file_only = {RETIRED_LOCK_FILE_ENV: str(locks / "gpu.lock")}
    root_only = {WORKSPACES_ROOT_ENV: str(workspaces)}
    file_and_root = {**file_only, **root_only}

    def runner_refusal(settings):
        for name in (RETIRED_LOCK_FILE_ENV, WORKSPACES_ROOT_ENV):
            if name in settings:
                monkeypatch.setenv(name, settings[name])
            else:
                monkeypatch.delenv(name, raising=False)
        manager = TrainingManager()
        with manager._lock:
            return manager._slot_refusal_locked(JOB_TYPES["training"])

    def shell_trains(settings, name):
        env = {k: v for k, v in os.environ.items()
               if k not in (RETIRED_LOCK_FILE_ENV, WORKSPACES_ROOT_ENV)}
        argv = [*base_run, "--run-dir", str(tmp_path / name)]
        return subprocess.run(argv, env={**env, **settings}, cwd=REPO, capture_output=True,
                              text=True, timeout=300)

    # The shell's job holds the lock its root names: the root-less service's
    # runner refuses as not configured; a service with the root names the
    # shell's job, a lock file beside the root changing nothing.
    shell_job = start_lock_holder("sleep", root_only, tmp_path)
    try:
        refused = runner_refusal(file_only)
        assert refused and f"The GPU lock cannot be used: {NOT_CONFIGURED}" in refused, refused
        assert "Nothing was started." in refused
        for service in (root_only, file_and_root):
            busy = runner_refusal(service)
            assert busy and "held by a training job (lock_holder.py" in busy, (service, busy)
    finally:
        shell_job.kill()
        shell_job.wait(10)
    assert _wait_free(workspaces / LOCK_FILE_NAME)

    # The service's job holds the root's lock: a shell with the root, with or
    # without a lock file, is refused naming it; a shell with only a lock file
    # is refused as not configured (it used to train beside the job).
    with GpuLock(workspaces / LOCK_FILE_NAME, job_type="training",
                 command="service-job").acquire():
        root_shell = shell_trains(root_only, "root")
        both_shell = shell_trains(file_and_root, "both")
        file_shell = shell_trains(file_only, "file")
    for done in (root_shell, both_shell):
        assert done.returncode == 1, done.stderr[-2000:]
        assert "is held by a training job (service-job" in done.stderr
    assert file_shell.returncode == 1, file_shell.stderr[-2000:]
    assert f"train_model: refused: {NOT_CONFIGURED}" in file_shell.stderr
    assert "Nothing was written." in file_shell.stderr
    assert not any((tmp_path / name).exists() for name in ("root", "both", "file"))
    assert list(locks.iterdir()) == [], "a lock file nobody else takes was created"


def test_windows_never_probes_a_pid(monkeypatch):
    """On Windows `os.kill(pid, 0)` terminates the process: the liveness hint
    is not given there."""
    monkeypatch.setattr(gpu_lock.sys, "platform", "win32")
    monkeypatch.setattr(gpu_lock.os, "kill", lambda *a: pytest.fail("os.kill called"))
    assert gpu_lock._holder_alive({"pid": os.getpid(), "host": gpu_lock.socket.gethostname()}) \
        is None


# --------------------------------------------------------------------------- across processes
@POSIX
def test_released_when_the_holder_exits_normally(root, tmp_path):
    holder = start_lock_holder("exit", {}, tmp_path)
    assert holder.wait(10) == 0
    assert probe(root / LOCK_FILE_NAME) is None
    assert not holder_path(root / LOCK_FILE_NAME).exists(), "a normal exit removes its description"


@POSIX
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_released_when_the_holder_is_killed(root, tmp_path, sig):
    path = root / LOCK_FILE_NAME
    holder = start_lock_holder("sleep", {}, tmp_path)
    try:
        assert f"pid {holder.pid}" in probe(path)
        holder.send_signal(sig)
        assert holder.wait(10) == -sig
        assert _wait_free(path), "the kernel releases the flock with the process"
        # The description is left behind by a killed holder; it decides nothing.
        GpuLock(path, job_type="test", command="y").acquire().release()
    finally:
        holder.kill()


@POSIX
def test_a_program_the_holder_starts_does_not_keep_the_lock(root, tmp_path):
    """close_fds=False: only close-on-exec keeps the descriptor from the child."""
    path = root / LOCK_FILE_NAME
    holder = start_lock_holder("spawn", {}, tmp_path)
    child = int(holder.stdout.readline().split()[1])
    try:
        assert holder.wait(10) == 0
        os.kill(child, 0)  # the grandchild still runs ...
        assert _wait_free(path), "... and does not hold the lock"
    finally:
        os.kill(child, signal.SIGKILL)


@POSIX
def test_a_child_forked_without_exec_keeps_the_lock_when_the_holder_does_not_release(
        root, tmp_path):
    """The stated limit: a forked child shares the open file, and so the lock,
    after a holder that exited without releasing (`os._exit`; SIGKILL alike);
    the message says the recorded holder exited, never that it holds."""
    path = root / LOCK_FILE_NAME
    holder = start_lock_holder("fork", {}, tmp_path)
    child = int(holder.stdout.readline().split()[1])
    try:
        assert holder.wait(10) == 0
        time.sleep(0.2)
        held_by = probe(path)
        assert held_by is not None, "the forked child inherited the lock"
        assert held_by.startswith("a process other than the one its description names")
        assert f"pid {holder.pid}" in held_by and "inherited its descriptor" in held_by
        with pytest.raises(GpuLockBusy, match="inherited its descriptor"):
            GpuLock(path, job_type="test", command="y").acquire(grace=0.2)
    finally:
        os.kill(child, signal.SIGKILL)
    assert _wait_free(path), "released once the last descriptor closes"


@POSIX
def test_a_holder_that_ends_normally_releases_the_lock_for_its_forked_child(root, tmp_path):
    """`release` unlocks the open file the child shares, so a child still
    running after a normal end does not keep the lock."""
    path = root / LOCK_FILE_NAME
    holder = start_lock_holder("fork-release", {}, tmp_path)
    child = int(holder.stdout.readline().split()[1])
    try:
        assert holder.wait(10) == 0
        os.kill(child, 0)  # the forked child still runs ...
        assert probe(path) is None, "... and does not hold the lock"
        assert not holder_path(path).exists()
    finally:
        os.kill(child, signal.SIGKILL)


@POSIX
def test_two_workspaces_share_one_lock(root, tmp_path):
    """Whatever workspace a job uses, the lock is the root's."""
    holder = start_lock_holder("sleep", {}, tmp_path)
    try:
        for workspace in ("ws_a", "ws_b"):
            (root / workspace).mkdir()
            with pytest.raises(GpuLockBusy):
                take_gpu_lock("test", f"measure_scorer.py --data-dir {root / workspace}")
    finally:
        holder.kill()
        holder.wait(10)


# --------------------------------------------------------------------------- the suite
def test_a_test_never_sees_the_deployments_lock_settings(tmp_path_factory):
    """What tests/conftest.py guarantees: a workspaces root of the test's own,
    an empty directory under the suite's temporary directory, whose lock is
    the test's; the next test sets the deployment's in the environment as an
    operator's shell that loaded the service's would."""
    own = Path(os.environ[WORKSPACES_ROOT_ENV])
    assert own.parent == tmp_path_factory.getbasetemp()
    assert lock_location() == own.resolve() / LOCK_FILE_NAME


def test_the_lock_settings_of_the_shell_never_reach_the_suite(tmp_path):
    env = {**os.environ, WORKSPACES_ROOT_ENV: str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
         f"{__file__}::test_a_test_never_sees_the_deployments_lock_settings"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert list(tmp_path.iterdir()) == [], "no lock file in the shell's root"


# --------------------------------------------------------------------------- who takes it
def _calls_to(path: Path, names) -> int:
    """How many calls in `path`'s code (not its strings) are to one of `names`."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Call) and (
        getattr(node.func, "id", None) in names or getattr(node.func, "attr", None) in names))


def _lock_takers(root: Path, under: str) -> list:
    """The Python files under `root / under`, at any depth, whose code calls
    `take_gpu_lock` or `GpuLock`, each by its path from `root`. Every
    directory is searched the same way, so a taker below scripts/
    (scripts/launch/, scripts/spikes/) is found as one in src/ is."""
    return sorted(path.relative_to(root).as_posix() for path in (root / under).rglob("*.py")
                  if _calls_to(path, {"take_gpu_lock", "GpuLock"}))


def test_a_lock_taker_below_the_top_directory_is_found(tmp_path):
    """Verification of INT-2, P-3: the taker search once read scripts/ alone,
    not the directories below it, so a new entry under scripts/launch/ would
    have gone unnoticed. A call in a string is not a take."""
    (tmp_path / "scripts" / "launch").mkdir(parents=True)
    (tmp_path / "scripts" / "launch" / "entry.py").write_text(
        "from src.utils.gpu_lock import take_gpu_lock\n"
        "lock = take_gpu_lock('training', 'entry.py')\n", encoding="utf-8")
    (tmp_path / "scripts" / "top.py").write_text("said = 'take_gpu_lock()'\n", encoding="utf-8")
    assert _lock_takers(tmp_path, "scripts") == ["scripts/launch/entry.py"]


def _functions_calling(path: Path, names) -> list:
    """The functions in `path` whose own body calls one of `names`."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                isinstance(call, ast.Call) and (getattr(call.func, "id", None) in names
                                                or getattr(call.func, "attr", None) in names)
                for call in ast.walk(node)):
            found.append(node.name)
    return found


def test_the_program_entries_take_the_lock_and_the_module_names_each_one():
    """Root-cause round, INT-2: the lock is taken by program entries only,
    never by the production code they call (`train()` takes none, so an
    in-process caller such as the deployment probe's training probes holds no
    lock), and this module's docstring, the one place that says who takes it,
    names every entry that does (it once left out setup_demo.py), by its path
    from the checkout. **The service is one** since the ops round's A3a: its
    serving lifecycle takes it for CUDA inference, in the load's one hold
    (`AppState._hold_gpu_for`), never in `build_pipeline` or the shared build
    it calls, so the probe's in-process builds hold no lock either. **So is
    the apply of saved data locations** (UI-06), for the instant of its write
    and in its one function (`settings_store.apply_saved`), so no job runs
    under the old lock while the workspaces folder changes."""
    repo = Path(__file__).resolve().parents[2]
    takers = _lock_takers(repo, "scripts")
    assert takers == ["scripts/measure_scorer.py", "scripts/setup_demo.py",
                      "scripts/train_model.py"]
    in_src = [name for name in _lock_takers(repo, "src") if name != "src/utils/gpu_lock.py"]
    assert in_src == ["src/api/main.py", "src/utils/settings_store.py"], (
        f"production code takes the lock itself: {in_src}")
    for name in takers + in_src:
        assert f"`{name}" in gpu_lock.__doc__, f"{name} is not named as a taker"
    assert _functions_calling(repo / "src/api/main.py", {"take_gpu_lock", "GpuLock"}) == [
        "_hold_gpu_for"]
    assert _functions_calling(repo / "src/utils/settings_store.py",
                              {"take_gpu_lock", "GpuLock"}) == ["apply_saved"]


def test_held_by_inference_is_the_one_rule_naming_the_serving_holder(root):
    """The ops round's A3b: `held_by_inference`, the one rule the job
    runner's refusal, the GPU chip and the probe name a serving holder by,
    reads the lock as `lock_state` does: held now by an inference job of
    this process (or of the pid asked), by its description; a free lock, a
    training holder, an undescribed holder or another pid is not."""
    from src.utils.gpu_lock import held_by_inference

    assert held_by_inference(lock_state()) is False                   # free
    with take_gpu_lock(gpu_lock.SERVING_JOB_TYPE, gpu_lock.SERVING_COMMAND):
        state = lock_state()
        assert held_by_inference(state) is True
        assert held_by_inference(state, os.getpid()) is True
        assert held_by_inference(state, os.getpid() + 1) is False
        holder_path(root / LOCK_FILE_NAME).unlink()                   # held, undescribed
        assert held_by_inference(lock_state()) is False
    with take_gpu_lock("training", "train_model.py"):
        assert held_by_inference(lock_state()) is False
    # A description left behind by an inference of this pid, with nothing held.
    stale = {"job_type": gpu_lock.SERVING_JOB_TYPE, "pid": os.getpid()}
    assert held_by_inference({"held_by": None, "holder": stale}) is False


def test_a_cli_is_refused_naming_the_serving_holder(root, monkeypatch, capsys):
    """I8: while this service's CUDA inference holds the lock (its
    description: `SERVING_JOB_TYPE` and `SERVING_COMMAND`, which names how to
    stop it and no path), a research CLI is refused before it reads anything,
    and its refusal names inference and how to stop it."""
    import scripts.measure_scorer as ms

    _deployment_registry(root, monkeypatch)
    with take_gpu_lock(gpu_lock.SERVING_JOB_TYPE, gpu_lock.SERVING_COMMAND):
        record = json.loads(holder_path(root / LOCK_FILE_NAME).read_text())
        status = ms._run_as_program(_measure_argv(root))
    err = capsys.readouterr().err
    assert status == 1
    assert "is held by an inference job (the SHEPHERD service's CUDA inference" in err
    assert "stop inference first with POST /api/v1/pipeline/stop" in err
    assert err.rstrip().endswith("Nothing was written.")
    assert str(root) not in record["command"], "the serving holder's command names a path"
    assert list((root / "registry").iterdir()) == [], "nothing was written"


# --------------------------------------------------------------------------- the CLIs
def _measure_argv(root: Path, workspace: str = "ws_b"):
    return ["--mode", "disease", "--checkpoint", str(root / workspace / "best.pt"),
            "--data-dir", str(root / workspace), "--cohort", "c1",
            "--registry", str(root / "registry")]


def _deployment_registry(root: Path, monkeypatch) -> None:
    """The (empty) registry `_measure_argv` names, made and named as the
    deployment's (`SHEPHERD_REGISTRY`): measure_scorer refuses any other before
    it takes the lock (BACKLOG 37), so these tests reach the lock's checks."""
    (root / "registry").mkdir(exist_ok=True)
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(root / "registry"))


def test_measure_scorer_refuses_a_busy_lock_before_anything_is_read(root, monkeypatch, capsys):
    """Before the device is resolved (no CUDA here, so `auto` would refuse with
    another message) and before any input is read (none of them exist)."""
    import scripts.measure_scorer as ms

    _deployment_registry(root, monkeypatch)
    with GpuLock(root / LOCK_FILE_NAME, job_type="training", command="train_model.py").acquire():
        status = ms._run_as_program(_measure_argv(root))
    err = capsys.readouterr().err
    assert status == 1
    assert err.startswith("measure_scorer: refused: the GPU lock ")
    assert "is held by a training job (train_model.py" in err
    assert err.rstrip().endswith("Nothing was written.")
    assert sorted(p.name for p in root.iterdir()) == sorted([LOCK_FILE_NAME, "registry"])
    assert list((root / "registry").iterdir()) == [], "nothing else was written"


def test_measure_scorer_holds_the_lock_for_its_run_and_releases_it(root, monkeypatch):
    import scripts.measure_scorer as ms

    seen = {}

    def run(args, *, registry):
        seen["held_by"] = probe(root / LOCK_FILE_NAME)
        seen["record"] = json.loads(holder_path(root / LOCK_FILE_NAME).read_text())
        raise RuntimeError("the run failed")

    monkeypatch.setattr(ms, "_run", run)
    _deployment_registry(root, monkeypatch)
    with pytest.raises(RuntimeError):
        ms.main(_measure_argv(root))
    assert seen["held_by"] and seen["record"]["job_type"] == "test"
    assert seen["record"]["command"] == "measure_scorer.py"
    assert probe(root / LOCK_FILE_NAME) is None, "released when main ends, by an exception too"


def test_measure_scorer_refuses_an_unusable_setting(root, monkeypatch, capsys):
    import scripts.measure_scorer as ms

    monkeypatch.setenv(WORKSPACES_ROOT_ENV, "workspaces")
    _deployment_registry(root, monkeypatch)
    assert ms._run_as_program(_measure_argv(root)) == 1
    assert "is not an absolute path" in capsys.readouterr().err


def test_train_model_refuses_a_busy_lock_before_anything_is_read(root, monkeypatch, caplog):
    import scripts.train_model as tm

    monkeypatch.setattr(sys, "argv", ["train_model.py", "--data-dir", str(root / "ws_a")])
    monkeypatch.setattr(tm, "_train_main", lambda args: pytest.fail("ran under a busy lock"))
    with GpuLock(root / LOCK_FILE_NAME, job_type="test", command="measure_scorer.py").acquire():
        with caplog.at_level(logging.ERROR):
            assert tm.main() == 1
    assert "train_model: refused: the GPU lock" in caplog.text
    assert "is held by a test job (measure_scorer.py" in caplog.text
    assert "Nothing was written." in caplog.text


def test_a_lock_file_that_cannot_be_opened_refuses_both_clis(tmp_path, monkeypatch, caplog,
                                                              capsys):
    import scripts.measure_scorer as ms
    import scripts.train_model as tm

    (tmp_path / "root").mkdir()
    dangling = tmp_path / "root" / LOCK_FILE_NAME
    dangling.symlink_to(tmp_path / "missing" / "gpu.lock")
    monkeypatch.setenv(WORKSPACES_ROOT_ENV, str(tmp_path / "root"))
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--data-dir", str(tmp_path / "ws")])
    monkeypatch.setattr(tm, "_train_main", lambda args: pytest.fail("ran without the lock"))
    with caplog.at_level(logging.ERROR):
        assert tm.main() == 1
    assert f"the GPU lock {dangling} cannot be opened" in caplog.text
    _deployment_registry(tmp_path, monkeypatch)
    assert ms._run_as_program(_measure_argv(tmp_path)) == 1
    err = capsys.readouterr().err
    assert f"refused: the GPU lock {dangling} cannot be opened" in err
    assert "Nothing was written." in err


def test_train_model_holds_the_lock_for_its_run_and_releases_it(root, monkeypatch):
    import scripts.train_model as tm

    seen = {}

    def run(args):
        seen["record"] = json.loads(holder_path(root / LOCK_FILE_NAME).read_text())
        seen["held_by"] = probe(root / LOCK_FILE_NAME)
        return 0

    monkeypatch.setattr(sys, "argv", ["train_model.py", "--data-dir", str(root / "ws_a")])
    monkeypatch.setattr(tm, "_train_main", run)
    assert tm.main() == 0
    assert seen["held_by"] and seen["record"]["job_type"] == "training"
    assert seen["record"]["command"] == "train_model.py"
    assert probe(root / LOCK_FILE_NAME) is None


@POSIX
def test_train_model_as_a_program_refuses_naming_the_holder(root, tmp_path):
    """The real program, as the runner and an operator start it: exit 1, the
    holder named on stderr, and no run directory."""
    workspace = root / "ws_a"
    workspace.mkdir()
    holder = start_lock_holder("sleep", {}, tmp_path)
    try:
        done = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "train_model.py"), "--data-dir",
             str(workspace)], capture_output=True, text=True, timeout=300, cwd=REPO,
            env={**os.environ, WORKSPACES_ROOT_ENV: str(root)})
    finally:
        holder.kill()
        holder.wait(10)
    assert done.returncode == 1
    assert f"is held by a training job (lock_holder.py, pid {holder.pid}" in done.stderr
    assert "Nothing was written." in done.stderr
    assert list(workspace.iterdir()) == []


def _recorded_commands(path: Path) -> list:
    """What each lock take in `path`'s code records as its command (the
    second argument of `take_gpu_lock`, or `GpuLock`'s ``command=``), as
    ``(kind, text)``: a literal's text, a name passed, or any other
    expression's source."""
    import ast

    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name == "take_gpu_lock":
            arg = node.args[1] if len(node.args) > 1 else next(
                k.value for k in node.keywords if k.arg == "command")
        elif name == "GpuLock":
            arg = next((k.value for k in node.keywords if k.arg == "command"), None)
            if arg is None or (isinstance(arg, ast.Name) and arg.id == "command"):
                continue                                      # the class's own pass-through
        else:
            continue
        found.append(("literal", arg.value) if isinstance(arg, ast.Constant) else
                     ("name", arg.id) if isinstance(arg, ast.Name) else
                     ("expression", ast.unparse(arg)))
    return found


def test_no_lock_taker_records_a_path_a_read_only_viewer_could_read():
    """T03 review leftover, verified in T06: `describe_holder` builds its
    words from the holder record (job type, command, pid, host, start), and
    every request reads them (the GPU chip's ⓘ, the Diagnosis card's
    refusal, the route's pending reason), where the one redaction finds an
    absolute path only. So no taker in this repository may record a command
    that names a path, relative or absolute: each records fixed words (the
    program's name, or the service's own words, whose one slash-holding part
    is the API route to stop inference). Fails when a taker starts recording
    its argv or a path."""
    import src.utils.settings_store as settings_store
    from src.utils.gpu_lock import SERVING_COMMAND

    constants = {"SERVING_COMMAND": SERVING_COMMAND,
                 "APPLY_COMMAND": settings_store.APPLY_COMMAND}
    seen = {}
    for under in ("src", "scripts"):
        for name in _lock_takers(REPO, under):
            for kind, command in _recorded_commands(REPO / name):
                # Fixed words only: a literal, or one of the service's constants;
                # an f-string or a variable could carry a path.
                assert kind == "literal" or command in constants, (name, command)
                seen[name] = constants.get(command, command)
    assert set(seen) >= {"scripts/train_model.py", "scripts/measure_scorer.py",
                         "scripts/setup_demo.py", "src/api/main.py",
                         "src/utils/settings_store.py"}, seen
    for name, text in seen.items():
        words = text.replace("/api/v1/pipeline/stop", "")
        assert "/" not in words and "\\" not in words and "~" not in words, (name, text)
