"""One write rule for every entry (the owner's decision on Codex's rule of 2026-12-16).

**The rule** (docs/working, DECISION D1-D3; `server_settings.write_apart`): a write
for a data location's purpose (a new workspace, a run, the GPU lock, an evaluation
record or a gene fixture: the workspaces folder; a cohort version, a report, a
results staging: the results registry; a source file: the source files folder; a
package: the transfer folder) is allowed only where Settings would allow that
folder. The place compared is the folder set for the write's purpose when the
write is, or lies inside, it (the anchor rule), else the write's own real path;
it is compared with every folder set for each data location `KEPT_APART` keeps
the purpose from, in effect or set and not in effect.

What is pinned here:

- **the decision table, typed here** (`REFUSED`, never computed from
  `KEPT_APART`): each purpose against each other data location, for each way a
  place can overlap a folder (is, lies inside, contains, through a link, by a
  second path to the folder) and two that are not overlaps (beside it, and a
  second path to a subfolder: BACKLOG 112, a documented limit asserted so a
  change is noticed), and for each origin of the protected folder (in effect,
  and set but not in effect, by a variable set at start);
- **the anchor rule**, by the prototype's rows: a workspace by name and by path
  at one place agree, a run and the GPU lock in a workspaces folder that is the
  transfer folder are refused, a source files folder set inside the workspaces
  folder refuses a new workspace there, one beside a workspace named by its path
  does not;
- **the words**: both places, where each came from, and the fix in Settings;
- **the runner's proof** (`job_progress.started_by_runner`, D3): only a child
  whose parent is the pid the runner named, beside an open record that pid owns,
  is a data job the runner started; a ``--progress-file`` given by hand proves
  nothing (BACKLOG 107).

Module: tests/unit/test_write_rule.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

W, R, INTAKE, S, T = "workspaces_root", "registry", "intake_dir", "sources_dir", "transfer_dir"
VARIABLE = {W: "SHEPHERD_WORKSPACES_ROOT", R: "SHEPHERD_REGISTRY", INTAKE: "SHEPHERD_INTAKE_DIR",
            S: "SHEPHERD_SOURCES_DIR", T: "SHEPHERD_TRANSFER_DIR"}
NAME = {W: "W", R: "R", INTAKE: "I", S: "S", T: "T"}

#: **The decision table** (purpose of the write, data location it is kept from): refused
#: when the place overlaps that folder. Typed here, from the rule's statement; the
#: workspaces folder and the registry are not kept apart (BACKLOG 74), and nothing is
#: kept from the import folder but a package.
REFUSED = {(W, S), (W, T), (R, S), (R, T), (S, W), (S, R), (S, T), (T, W), (T, R), (T, INTAKE),
           (T, S)}
#: The purposes that are written (the import folder has no writer).
WRITERS = (W, R, S, T)
#: How the write's place stands to the protected folder, and whether that overlaps it.
RELATIONS = {"is": True, "lies inside": True, "contains": True, "through a link": True,
             "by a second path": True, "beside": False, "second path to a subfolder": False}
#: For a protected folder set but not in effect: the older data location set at the same
#: path, whose reader keeps it in effect and refuses the newer one (by the purpose, so
#: the blocker itself is never one the purpose is kept from, but for a package).
BLOCKER = {(W, S): R, (R, S): W, (T, S): W, (W, T): INTAKE, (R, T): INTAKE, (S, T): INTAKE}


def _rows():
    rows = []
    for key in WRITERS:
        for other in (W, R, INTAKE, S, T):
            if other == key:
                continue
            origins = ["in effect"] + (["set, not in effect"] if (key, other) in BLOCKER else [])
            for origin in origins:
                for relation, overlaps in RELATIONS.items():
                    expected = "refuse" if overlaps and (key, other) in REFUSED else "allow"
                    rows.append(pytest.param(key, other, origin, relation, expected,
                                             id=f"{NAME[key]}-vs-{NAME[other]}-{origin}-"
                                                f"{relation}-{expected}"))
    return rows


def _tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _no_folders(monkeypatch, tmp_path) -> None:
    """No data location set (the suite sets a workspaces folder for every test), no
    saved settings file, and this process no child of the runner."""
    from src.utils.job_progress import OWNER_ENV

    for variable in VARIABLE.values():
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.delenv(OWNER_ENV, raising=False)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))


class _SecondPath:
    """`server_settings`' `os` with each alias a second path to its target, as a
    bind mount is (`test_data_locations_explicit._SecondPath`)."""

    def __init__(self, aliases: dict) -> None:
        self.aliases = aliases

    def __getattr__(self, name: str):
        return getattr(os, name)

    def stat(self, path, *args, **kwargs):
        path = Path(path)
        for alias, target in self.aliases.items():
            if path == alias or alias in path.parents:
                path = target / path.relative_to(alias)
        return os.stat(path, *args, **kwargs)


@pytest.mark.parametrize("key, other, origin, relation, expected", _rows())
def test_a_write_is_allowed_where_settings_would_allow_its_folder(tmp_path, monkeypatch, key,
                                                                  other, origin, relation,
                                                                  expected):
    """The table: a write for `key` at a place that stands in `relation` to the
    folder `other` is set to (`origin`) is refused exactly when `REFUSED` keeps
    `key` from `other` and the relation is an overlap; nothing is made either way."""
    from src.config import server_settings

    _no_folders(monkeypatch, tmp_path)
    top = tmp_path / "top"
    there = top / "big" / "there"
    alias, alias2, link = top / "mounts" / "alias", top / "mounts" / "alias2", top / "link"
    for folder in (there / "inner", alias, alias2):
        folder.mkdir(parents=True)
    link.symlink_to(there, target_is_directory=True)
    there, alias, alias2 = there.resolve(), alias.resolve(), alias2.resolve()
    monkeypatch.setattr(server_settings, "os", _SecondPath({alias: there,
                                                            alias2: there / "inner"}))
    place = {"is": there, "lies inside": there / "x", "contains": there.parent,
             "through a link": link / "x", "by a second path": alias / "x",
             "beside": there.parent / "beside", "second path to a subfolder": alias2 / "x"}
    monkeypatch.setenv(VARIABLE[other], str(there))
    if origin == "set, not in effect":
        monkeypatch.setenv(VARIABLE[BLOCKER[(key, other)]], str(there))
    assert server_settings._set_folder(other, None) == (there, origin)
    before = _tree(tmp_path)

    try:
        server_settings.write_apart(key, place[relation], what="The write")
        got, words = "allow", ""
    except server_settings.KeptApart as exc:
        got, words, raised = "refuse", str(exc), exc
    assert got == expected, words
    if got == "refuse":
        # A package is kept from the blocker too, which is then named first.
        named = (other if origin == "in effect" or (key, BLOCKER[(key, other)]) not in REFUSED
                 else BLOCKER[(key, other)])
        assert (raised.key, raised.other) == (key, named)
        assert f"{there} ({origin if named == other else 'in effect'})" in words, words
        assert "Settings › Data locations" in words and words.endswith(
            "Nothing was moved or removed."), words
    assert _tree(tmp_path) == before


def _folders(tmp_path, monkeypatch, **set_at) -> dict:
    """Folders W, S, T, R, X under `tmp_path` (made), and each data location of
    `set_at` set by its variable to the folder named (a letter, or a path below)."""
    _no_folders(monkeypatch, tmp_path)
    made = {name: (tmp_path / name) for name in ("W", "S", "T", "R", "X")}
    for folder in made.values():
        folder.mkdir(parents=True)
    (made["W"] / "demo").mkdir()
    (made["W"] / "srcin").mkdir()
    (made["X"] / "src").mkdir()
    made = {name: folder.resolve() for name, folder in made.items()}
    for key, where in set_at.items():
        monkeypatch.setenv(VARIABLE[globals()[key]], str(made[where[0]] / where[1:].lstrip("/")
                                                         if len(where) > 1 else made[where]))
    return made


APART = {"W": "W", "S": "S", "T": "T", "R": "R"}
W_IS_T = {"W": "W", "T": "W", "S": "S", "R": "R"}
#: The prototype's rows (Design A §1): the configuration, the purpose, the place, the answer.
ANCHOR_ROWS = [
    ("W=T: a new workspace by name W/new", W_IS_T, W, "W/new", "refuse"),
    ("W=T: the GPU lock", W_IS_T, W, "W/.shepherd-gpu.lock", "refuse"),
    ("W=T: a run in W/demo", W_IS_T, W, "W/demo/runs/r", "refuse"),
    ("W=T: a workspace outside every folder", W_IS_T, W, "X/ws", "allow"),
    ("apart: a build by path into S", APART, W, "S/x", "refuse"),
    ("apart: a build by path into T", APART, W, "T/x", "refuse"),
    ("apart: a build by path elsewhere", APART, W, "X/ws2", "allow"),
    ("apart: the demo W/demo2", APART, W, "W/demo2", "allow"),
    ("apart: the GPU lock", APART, W, "W/.shepherd-gpu.lock", "allow"),
    ("S set at R (109): a report in R", {**APART, "S": "R"}, R, "R/versions/v/reports",
     "refuse"),
    ("apart: a report in R", APART, R, "R/versions/v/reports", "allow"),
    ("S set inside W: a new workspace W/new", {**APART, "S": "W/srcin"}, W, "W/new",
     "refuse"),
    ("S beside a workspace named by path", {**APART, "S": "X/src"}, W, "X/ws", "allow"),
    ("apart: an evaluation record in T", APART, W, "T/pkg/checkpoints/evaluations.json",
     "refuse"),
    ("apart: a package in T", APART, T, "T/pkg", "allow"),
    ("apart: a source file in S", APART, S, "S/hpo", "allow"),
]


@pytest.mark.parametrize("label, set_at, key, at, expected", ANCHOR_ROWS,
                         ids=[row[0] for row in ANCHOR_ROWS])
def test_the_place_compared_is_the_folder_set_for_the_purpose_else_the_path(
        tmp_path, monkeypatch, label, set_at, key, at, expected):
    """The anchor rule: a write inside the folder set for its purpose is judged as
    that folder, so by name and by path agree; a write elsewhere is judged by its own
    path, and the folders beside it are never taken for one of its purpose."""
    from src.config import server_settings

    made = _folders(tmp_path, monkeypatch, **set_at)
    target = made[at[0]] / at[2:]
    before = _tree(tmp_path)
    try:
        server_settings.write_apart(key, target, what="The write")
        got = "allow"
    except server_settings.KeptApart as exc:
        got = "refuse"
        assert str(target) in str(exc)
    assert got == expected
    assert _tree(tmp_path) == before


def test_the_words_name_both_places_where_each_came_from_and_the_fix(tmp_path, monkeypatch):
    """Anchored: the place, the folder it would be written in and the folder that
    one overlaps, each with where it came from, why, and the fix in Settings with both
    variables. By path: the place and the folder, and "Name a place outside it"."""
    from src.config import server_settings

    made = _folders(tmp_path, monkeypatch, **{**W_IS_T, "R": "R"})
    w, s = made["W"], made["S"]
    with pytest.raises(server_settings.KeptApart) as raised:
        server_settings.write_apart(W, w / "newws", what="The workspace")
    assert str(raised.value) == (
        f"The workspace {w / 'newws'} would be written in the workspaces folder {w} (in "
        f"effect), which is the transfer folder {w} (set, not in effect). The transfer folder "
        "is kept apart from the other data folders, so no package lands among their files: "
        "give a folder outside each. Correct one of the two in Settings › Data locations "
        "(Ref: SHEPHERD_WORKSPACES_ROOT, SHEPHERD_TRANSFER_DIR). A variable set at start wins "
        "over Settings. Nothing was moved or removed.")
    assert (raised.value.key, raised.value.other) == (W, T)
    with pytest.raises(server_settings.KeptApart) as raised:
        server_settings.write_apart(W, s / "x", what="The workspace")
    assert str(raised.value) == (
        f"The workspace {s / 'x'} lies inside the source files folder {s} (in effect). The "
        "source files folder is kept apart from the workspaces folder and the results "
        "registry, so neither lists the other's files: give a folder outside each. Name a "
        "place outside it, or correct the folders in Settings › Data locations (Ref: "
        "SHEPHERD_SOURCES_DIR). Nothing was moved or removed.")


def test_a_commands_own_folders_refused_say_the_fix_too(tmp_path, monkeypatch):
    """The refusal of two of a command's own folders keeps its words and adds how to
    fix it, naming both variables (Codex: say what to correct)."""
    from src.config import server_settings

    made = _folders(tmp_path, monkeypatch, W="W")
    with pytest.raises(server_settings.KeptApart) as raised:
        server_settings.command_folders_apart({S: made["W"]}, flags={S: "--sources-dir"})
    assert str(raised.value).startswith(
        f"the source files folder {made['W']} (--sources-dir) is the workspaces folder "
        f"{made['W']} (in effect). The source files folder is kept apart")
    assert str(raised.value).endswith(
        "Name another folder, or correct the folders in Settings › Data locations (Ref: "
        "SHEPHERD_SOURCES_DIR, SHEPHERD_WORKSPACES_ROOT).")


def test_a_write_is_checked_reading_only_the_settings(tmp_path, monkeypatch):
    """`write_apart` reads the settings and nothing else, and a data job the runner
    started (`in_effect` False, no folder of its own) compares a write with nothing."""
    from src.config import server_settings

    made = _folders(tmp_path, monkeypatch, W="W", T="W")
    read = []
    for key, reader in list(server_settings._READERS.items()):
        monkeypatch.setitem(server_settings._READERS, key,
                            lambda environ=None, key=key, reader=reader:
                            read.append(key) or reader(environ))
    server_settings.command_folders_apart({}, flags={}, in_effect=False,
                                          writes=((W, made["W"] / "x", "The workspace"),))
    assert read == []
    with pytest.raises(server_settings.KeptApart):
        server_settings.write_apart(W, made["W"] / "x", what="The workspace")
    assert read


# --------------------------------------------------------------------------- the runner's proof
JOB = "sources-20261216-000000-abcdef"


def _record(records: Path, job_id: str = JOB, **fields) -> Path:
    """A record as the runner writes it before its child starts (`_spawn_locked`)."""
    from src.utils.job_progress import RECORD_FORMAT, record_path

    records.mkdir(parents=True, exist_ok=True)
    record = {"format": RECORD_FORMAT, "job_id": job_id, "kind": "sources", "resource": "data",
              "status": "starting", "owner_pid": os.getppid(), "owner_identity": None,
              "pid": None, "started": "2026-12-16T00:00:00Z", "ended": None,
              "exit_code": None, "error_message": None, "inputs": {}, "owned_paths": [],
              **fields}
    path = record_path(records, job_id)
    path.write_text(json.dumps(record))
    return path


@pytest.fixture
def runner(monkeypatch):
    """This process as a data job's child: the runner's pid (this process's parent)
    in OWNER_ENV, the progress file it would be given, and its records directory."""
    from src.utils import job_progress

    monkeypatch.setattr(job_progress, "_given", None)
    monkeypatch.setenv(job_progress.OWNER_ENV, str(os.getppid()))
    records = job_progress.job_records_directory()
    assert records is not None
    return records, job_progress.progress_file(records, JOB)


def test_a_child_the_runner_started_is_known_by_its_record_and_its_parent(runner, monkeypatch):
    """D3: OWNER_ENV is this process's parent, the record beside the progress file
    given reads with an open status and names that pid as its owner: started by the
    runner, given the file or once its `JobProgress` was built with it."""
    from src.utils import job_progress

    records, progress = runner
    _record(records)
    assert job_progress.started_by_runner(progress) is True
    assert job_progress.started_by_runner() is False
    job_progress.JobProgress(progress)
    assert job_progress.started_by_runner() is True
    for status in ("running", "stopping"):
        _record(records, status=status)
        assert job_progress.started_by_runner(progress) is True


def test_nothing_else_proves_the_runner_started_this_process(runner, monkeypatch, tmp_path):
    """A progress file given by hand (no OWNER_ENV), a forged OWNER_ENV with no
    record, a record another pid owns or one that ended, OWNER_ENV naming another
    pid, and a progress file that is not beside the record: none is started by the
    runner (BACKLOG 107)."""
    from src.utils import job_progress

    records, progress = runner
    assert job_progress.started_by_runner(progress) is False  # forged OWNER_ENV, no record
    _record(records, owner_pid=os.getppid() + 1)
    assert job_progress.started_by_runner(progress) is False  # another owner
    for status in ("completed", "failed", "interrupted"):
        _record(records, status=status)
        assert job_progress.started_by_runner(progress) is False  # ended
    _record(records)
    assert job_progress.started_by_runner(progress) is True
    assert job_progress.started_by_runner(tmp_path / f"{JOB}.progress.json") is False
    assert job_progress.started_by_runner(records / "elsewhere.progress.json") is False
    monkeypatch.setenv(job_progress.OWNER_ENV, str(os.getppid() + 1))
    _record(records, owner_pid=os.getppid() + 1)
    assert job_progress.started_by_runner(progress) is False  # not this process's parent
    monkeypatch.delenv(job_progress.OWNER_ENV)
    _record(records)
    assert job_progress.started_by_runner(progress) is False  # by hand: --progress-file only


def test_a_child_with_no_records_directory_is_not_proven(runner, monkeypatch):
    """Without a state directory the runner keeps no records (tests, the probe): its
    child compares with the settings as a command by hand does."""
    from src.utils import job_progress

    records, progress = runner
    _record(records)
    monkeypatch.delenv("SHEPHERD_STATE_DIR")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.delenv("HOME", raising=False)
    assert job_progress.job_records_directory() is None
    assert job_progress.started_by_runner(progress) is False


def test_a_proven_child_skips_the_shared_writers_check_and_reads_no_setting(
        runner, tmp_path, monkeypatch):
    """`job_write_apart`: the check of `write_apart` in every process but a data job
    the runner started, which keeps the places it was given and reads no setting."""
    from src.config import server_settings
    from src.utils import job_progress

    owner = os.environ[job_progress.OWNER_ENV]
    made = _folders(tmp_path, monkeypatch, W="W", T="W")
    monkeypatch.setenv(job_progress.OWNER_ENV, owner)
    # The records of the settings file in use now (one directory per file).
    records = job_progress.job_records_directory()
    progress = job_progress.progress_file(records, JOB)
    with pytest.raises(server_settings.KeptApart):
        job_progress.job_write_apart(W, made["W"] / "x", what="The workspace")
    _record(records)
    job_progress.JobProgress(progress)
    read = []
    for key, reader in list(server_settings._READERS.items()):
        monkeypatch.setitem(server_settings._READERS, key,
                            lambda environ=None, key=key, reader=reader:
                            read.append(key) or reader(environ))
    job_progress.job_write_apart(W, made["W"] / "x", what="The workspace")
    assert read == []


# --------------------------------------------------------------------------- the choke points
def _digest(root: Path) -> dict:
    """Every path under `root` with its bytes (a folder: None), for "byte-identical"."""
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def test_cp1_the_workspace_publish_keeps_the_rule(tmp_path, monkeypatch):
    """`write_and_publish`, every new workspace's one publish (build, demo, import):
    refused with ``kept_apart`` inside the transfer folder by path, and in a workspaces
    folder that is the transfer folder by name, before its staging is made; written
    elsewhere."""
    from src.kg.workspace_build import BuildRefused, write_and_publish

    def write(staging: Path) -> None:
        (staging / "split_manifest.json").write_text("{}")

    made = _folders(tmp_path, monkeypatch, **APART)
    before = _digest(tmp_path)
    with pytest.raises(BuildRefused) as raised:
        write_and_publish(made["T"] / "ws", write)
    assert raised.value.reason == "kept_apart"
    assert str(raised.value).endswith("Nothing was moved or removed. Nothing was written.")
    assert _digest(tmp_path) == before
    write_and_publish(made["X"] / "ws", write)
    assert (made["X"] / "ws" / "split_manifest.json").is_file()

    made = _folders(tmp_path / "again", monkeypatch, **W_IS_T)
    before = _digest(made["W"])
    with pytest.raises(BuildRefused, match="would be written in the workspaces folder"):
        write_and_publish(made["W"] / "new", write)
    assert _digest(made["W"]) == before


def test_cp1b_an_import_into_a_workspace_here_keeps_the_rule(tmp_path, monkeypatch):
    """`_reused_workspace` (``--into``): refused with ``kept_apart`` before the
    workspace is read; with the folders apart the import goes on to its own checks."""
    from types import SimpleNamespace

    from src.evaluation import package_transfer

    request = SimpleNamespace(workspaces_root=None, into="ws1", job_id="package_import-1")
    made = _folders(tmp_path, monkeypatch, **W_IS_T)
    request.workspaces_root = made["W"]
    before = _digest(tmp_path)
    with pytest.raises(package_transfer.TransferRefused) as raised:
        package_transfer._reused_workspace(request, tmp_path / "pkg", None, None, None)
    assert (raised.value.reason, raised.value.stage) == ("kept_apart", "workspace")
    assert "would be written in the workspaces folder" in raised.value.words
    assert _digest(tmp_path) == before
    made = _folders(tmp_path / "again", monkeypatch, **APART)
    request.workspaces_root = made["W"]
    with pytest.raises(package_transfer.TransferRefused) as raised:
        package_transfer._reused_workspace(request, tmp_path / "pkg", None, None, None)
    assert raised.value.reason == "workspace"  # past the rule: ws1 is not there


def test_cp2_the_run_directory_keeps_the_rule(tmp_path, monkeypatch):
    """`propose_run_dir`, `check_run_dir_free` and `claim_run_dir` (every run, by the
    CLI, the service and the demo): refused for a workspace in the transfer folder,
    for one in a workspaces folder that is the transfer folder, and for a run
    directory given there, before anything is created; claimed elsewhere."""
    from src.config.model_types import ENCODER_KINDS
    from src.utils.checkpoint_paths import check_run_dir_free, claim_run_dir, propose_run_dir

    made = _folders(tmp_path, monkeypatch, **APART)
    (made["T"] / "ws").mkdir()
    (made["X"] / "ws").mkdir()
    before = _digest(tmp_path)
    with pytest.raises(ValueError, match=r"^The workspace .+ lies inside the transfer folder"):
        propose_run_dir(made["T"] / "ws", ENCODER_KINDS[0])
    with pytest.raises(ValueError, match="lies inside the transfer folder"):
        check_run_dir_free(made["T"] / "ws" / "runs" / "r", data_dir=made["T"] / "ws")
    with pytest.raises(ValueError, match=r"^The run directory .+ lies inside the transfer"):
        claim_run_dir(made["T"] / "r", data_dir=made["X"] / "ws")
    assert _digest(tmp_path) == before
    run = claim_run_dir(propose_run_dir(made["X"] / "ws", ENCODER_KINDS[0]),
                        data_dir=made["X"] / "ws")
    assert (run / "checkpoints").is_dir()

    made = _folders(tmp_path / "again", monkeypatch, **W_IS_T)
    before = _digest(made["W"])
    with pytest.raises(ValueError, match="would be written in the workspaces folder"):
        claim_run_dir(made["W"] / "demo" / "runs" / "r", data_dir=made["W"] / "demo")
    assert _digest(made["W"]) == before


def test_cp3_the_gpu_lock_keeps_the_rule(tmp_path, monkeypatch):
    """`take_gpu_lock` and `lock_state` (D2): with the workspaces folder the transfer
    folder, the lock is refused before its file is made, and its state says why;
    with the folders apart it is taken."""
    from src.utils import gpu_lock

    made = _folders(tmp_path, monkeypatch, **W_IS_T)
    before = _digest(tmp_path)
    with pytest.raises(gpu_lock.GpuLockKeptApart) as raised:
        gpu_lock.take_gpu_lock("training", "test_write_rule")
    assert raised.value.other == T
    assert str(raised.value).startswith(f"The GPU lock {made['W'] / gpu_lock.LOCK_FILE_NAME} "
                                        "would be written in the workspaces folder")
    state = gpu_lock.lock_state()
    assert (state["configured"], state["problem"]) == (False, str(raised.value))
    assert _digest(tmp_path) == before
    made = _folders(tmp_path / "again", monkeypatch, **APART)
    assert gpu_lock.lock_state()["problem"] is None
    with gpu_lock.take_gpu_lock("training", "test_write_rule"):
        assert (made["W"] / gpu_lock.LOCK_FILE_NAME).exists()


def test_cp4_a_cohort_version_keeps_the_rule(tmp_path, monkeypatch):
    """`commit_import` (import_cohort and Datasets › Evaluation data › Import): with
    the source files folder set at the registry (BACKLOG 109's configuration),
    refused with the registry, before anything else; apart, it goes on to its own
    checks."""
    from src.evaluation import cohort_registry

    made = _folders(tmp_path, monkeypatch, **{**APART, "S": "R"})
    before = _digest(tmp_path)
    with pytest.raises(cohort_registry.RegistryRefused) as raised:
        cohort_registry.commit_import(None, made["R"], "0" * 16)
    assert str(raised.value).startswith(f"The cohort version {made['R'] / 'versions'} would "
                                        "be written in the results registry")
    assert str(raised.value).endswith("Nothing was written.")
    assert _digest(tmp_path) == before
    _folders(tmp_path / "again", monkeypatch, **APART)
    with pytest.raises(cohort_registry.CohortVersionRefused, match="is not a preview id"):
        cohort_registry.commit_import(None, made["R"], "x")


def test_cp5_the_report_store_keeps_the_rule(tmp_path, monkeypatch):
    """`report_store_directory(create=True)` (a measurement's report, a usage or
    note entry, an imported run): refused before the store is made when the source
    files folder is set at the registry; made apart; a read is never refused."""
    from types import SimpleNamespace

    from src.evaluation import cohort_registry

    made = _folders(tmp_path, monkeypatch, **{**APART, "S": "R"})
    version = SimpleNamespace(directory=made["R"] / "versions" / "v")
    version.directory.mkdir(parents=True)
    before = _digest(tmp_path)
    with pytest.raises(cohort_registry.RegistryRefused, match=r"^The report store .+ would be "
                       r"written in the results registry .+ Nothing was written\.$"):
        cohort_registry.report_store_directory(version, create=True)
    assert cohort_registry.report_store_directory(version) is None
    assert _digest(tmp_path) == before
    _folders(tmp_path / "again", monkeypatch, **APART)
    assert cohort_registry.report_store_directory(version, create=True).is_dir()


def test_cp5b_the_test_results_staging_keeps_the_rule(tmp_path, monkeypatch):
    """`owned_staging` (a package import's test results): refused before
    ``.incoming`` is made; made and removed apart."""
    from src.evaluation import package_results
    from src.evaluation.cohort_registry import RegistryRefused

    made = _folders(tmp_path, monkeypatch, **{**APART, "T": "R"})
    before = _digest(tmp_path)
    with pytest.raises(RegistryRefused, match=r"^The test results' staging .+ the transfer "
                       r"folder .+ Nothing was written\.$"):
        with package_results.owned_staging(made["R"], "package_import-1"):
            pass
    assert _digest(tmp_path) == before
    _folders(tmp_path / "again", monkeypatch, **APART)
    with package_results.owned_staging(made["R"], "package_import-1") as staging:
        assert staging.is_dir()
    assert not staging.exists()


def test_cp6_the_evaluation_record_keeps_the_rule(tmp_path, monkeypatch):
    """`register_report` (measure --record, record_evaluation, Test › Register, an
    import's results): a checkpoint inside a package in the transfer folder gets no
    ledger and no lock there; one elsewhere is registered."""
    from src.evaluation.registration import RegistrationRefused, register_report
    from tests.fixtures.report_store import store_report
    from tests.unit.test_evaluation_sidecar import registered_report

    made = _folders(tmp_path, monkeypatch, **APART)
    weights = b"the weights"
    import hashlib

    report = registered_report()
    report["manifest"]["artifact_digests"]["checkpoint"] = hashlib.sha256(weights).hexdigest()
    stored = store_report(made["R"], report)
    for where in ("T", "X"):
        directory = made[where] / "pkg" / "runs" / "r1" / "checkpoints"
        directory.mkdir(parents=True)
        (directory / "best.pt").write_bytes(weights)
    before = _digest(made["T"])
    with pytest.raises(RegistrationRefused, match=(
            r"is not registered: The evaluation record .+evaluations\.json lies inside the "
            r"transfer folder .+ Nothing was written to .+evaluations\.json\.$")):
        register_report(stored, checkpoint=made["T"] / "pkg" / "runs" / "r1" / "checkpoints"
                        / "best.pt", registered_at="2026-12-16T00:00:00Z")
    assert _digest(made["T"]) == before
    result = register_report(stored, checkpoint=made["X"] / "pkg" / "runs" / "r1"
                             / "checkpoints" / "best.pt", registered_at="2026-12-16T00:00:00Z")
    assert result.outcome == "registered"


def test_cp7_the_source_store_keeps_the_rule(tmp_path, monkeypatch):
    """`acquire` (acquire_sources by hand and an import's sources): a store root in
    the workspaces folder is refused before its staging is made."""
    from src.config.server_settings import KeptApart
    from src.kg.acquire import acquire

    made = _folders(tmp_path, monkeypatch, **APART)
    before = _digest(tmp_path)
    with pytest.raises(KeptApart, match=r"^The source store .+ is the workspaces folder"):
        acquire(made["W"], [], job_id="sources-1", policy=None)
    assert _digest(tmp_path) == before
    assert acquire(made["S"], [], job_id="sources-1", policy=None) == []


def test_cp8_the_package_keeps_the_rule(tmp_path, monkeypatch):
    """`export_package`: a transfer folder that is the workspaces folder is refused
    with ``kept_apart`` before anything is read; apart, the export goes on to its
    own checks (here the drive's)."""
    from src.evaluation.package_transfer import ExportRequest, TransferRefused, export_package

    made = _folders(tmp_path, monkeypatch, **APART)

    def request(transfer: Path) -> ExportRequest:
        return ExportRequest(transfer_dir=transfer, device=0, name="p", contents="workspace",
                             workspace_dir=made["X"] / "ws", workspace_name="ws",
                             fingerprint="a" * 64, runs=(), model=None, sources_dir=None,
                             sources={}, job_id="package_export-1")

    before = _digest(tmp_path)
    with pytest.raises(TransferRefused) as raised:
        export_package(request(made["W"]), progress=None)
    assert (raised.value.reason, raised.value.stage) == ("kept_apart", "checking")
    assert raised.value.words.startswith(f"The package {made['W']} is the workspaces folder")
    assert _digest(tmp_path) == before
    with pytest.raises(TransferRefused) as raised:
        export_package(request(made["T"]), progress=None)
    assert raised.value.reason == "drive_gone"  # past the rule


def test_cp9_the_gene_fixture_keeps_the_rule(tmp_path, monkeypatch):
    """`publish_gene_fixture` (derive_task_fixture): refused in a workspace inside
    the transfer folder before its folder is made; written elsewhere."""
    from src.kg.task_fixture import FIXTURE_SPLITS, TaskFixtureError, publish_gene_fixture

    made = _folders(tmp_path, monkeypatch, **APART)
    rows = {split: [] for split in FIXTURE_SPLITS}
    (made["T"] / "ws").mkdir()
    before = _digest(tmp_path)
    with pytest.raises(TaskFixtureError, match=r"^The gene fixture .+ lies inside the transfer"):
        publish_gene_fixture(made["T"] / "ws", rows, {})
    assert _digest(tmp_path) == before
    assert publish_gene_fixture(made["X"] / "ws", rows, {})["files"]


def test_cp10_create_suggested_folder_keeps_the_rule(tmp_path, monkeypatch):
    """Settings › Create suggested folder (G11): no workspaces folder is made inside
    a transfer folder set at ``~/SHEPHERD-data``; with none set, it is made."""
    pytest.importorskip("gradio")
    from src.webui.components.data_locations import create_folder

    _no_folders(monkeypatch, tmp_path)
    home = tmp_path / "home"
    (home / "SHEPHERD-data").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(VARIABLE[T], str(home / "SHEPHERD-data"))
    before = _digest(tmp_path)
    path, said = create_folder(W)
    assert path is None
    assert said.startswith(f"The suggested workspaces folder "
                           f"{(home / 'SHEPHERD-data').resolve() / 'workspaces'} lies inside "
                           "the transfer folder")
    assert _digest(tmp_path) == before
    monkeypatch.delenv(VARIABLE[T])
    path, said = create_folder(W)
    assert path is not None and path.is_dir()


# --------------------------------------------------------------------------- the service's start
def test_a_data_jobs_folders_are_kept_apart_before_its_record_and_its_child(tmp_path,
                                                                           monkeypatch):
    """`start_data_job(folders=)`: the folders a data job's arguments pass are
    compared, in the start's one reading, with every folder set, before the record is
    written and the child started: a build or an import whose workspaces folder is
    the transfer folder set (G2), a Get whose source files folder is the transfer
    folder set (G8), an import whose workspaces folder is the source files folder
    set (G9), and an export that would write a package around the workspace it reads
    are refused, "Nothing was started."; folders apart start."""
    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    reached = []
    monkeypatch.setattr(manager, "_data_start_locked", lambda *a: reached.append(a[1]) or "")
    made = _folders(tmp_path, monkeypatch, **W_IS_T)
    s_is_t = _folders(tmp_path / "g8", monkeypatch, **{**APART, "T": "S"})
    w_is_s = _folders(tmp_path / "g9", monkeypatch, **{**APART, "S": "W"})
    cases = [
        (W_IS_T, made, "build", lambda m: {W: m["W"]}, None, "is the workspaces folder"),
        (W_IS_T, made, "package_import", lambda m: {W: m["W"]}, None, "is the workspaces"),
        ({**APART, "T": "S"}, s_is_t, "sources", lambda m: {S: m["S"]}, None,
         "is the source files folder"),
        ({**APART, "S": "W"}, w_is_s, "package_import", lambda m: {W: m["W"]}, None,
         "is the workspaces folder"),
        (APART, s_is_t, "package_export", lambda m: {T: m["T"]},
         lambda m: m["T"] / "ws", "contains the workspace"),
    ]
    for set_at, folders_of, kind, folders, workspace, words in cases:
        _no_folders(monkeypatch, tmp_path)
        for key, where in set_at.items():
            monkeypatch.setenv(VARIABLE[globals()[key]], str(
                folders_of[where[0]] / where[2:] if len(where) > 1 else folders_of[where]))
        result = manager.start_data_job(
            kind, job_id=manager.new_job_id(kind), args=[], inputs={}, owned_paths=[],
            folders=folders(folders_of),
            workspace=workspace(folders_of) if workspace else None)
        assert result["success"] is False, (kind, result)
        assert result["error"][:1].isupper(), result["error"]
        assert words in result["error"] and result["error"].endswith(
            "Settings › Data locations (Ref: SHEPHERD_TRANSFER_DIR). Nothing was started."
            if workspace else "Nothing was started."), result["error"]
    assert reached == []
    apart = _folders(tmp_path / "apart", monkeypatch, **APART)
    for kind, folders in (("build", {W: apart["W"]}), ("sources", {S: apart["S"]}),
                          ("package_export", {T: apart["T"], S: apart["S"], R: apart["R"]}),
                          ("package_import", {W: apart["W"], S: apart["S"]})):
        result = manager.start_data_job(kind, job_id=manager.new_job_id(kind), args=[],
                                        inputs={}, owned_paths=[], folders=folders)
        assert result["success"] is True, result
    assert len(reached) == 4


# --------------------------------------------------------------------------- BACKLOG 107
def test_a_progress_file_given_by_hand_is_compared_in_effect(tmp_path, monkeypatch):
    """BACKLOG 107: ``--progress-file`` given by hand to acquire_sources.py,
    export_package.py or import_package.py skipped the comparison with the folders
    in effect, and wrote the source file, the package or the workspace into the
    workspaces folder. It proves nothing now (D3): each is refused exactly as
    without it (exit 2 by the command), nothing written; only the runner's proof
    (`started_by_runner`) leaves a job to compare its own folders."""
    import acquire_sources
    import export_package
    import import_package

    from tests.unit.test_data_locations_explicit import (
        _acquire_request,
        _export_request,
        _import_request,
    )

    made = _folders(tmp_path, monkeypatch, **APART)
    package = tmp_path / "package"
    package.mkdir()
    (made["W"] / "ws1").mkdir()
    before = _tree(tmp_path)
    by_hand = str(tmp_path / "home" / "by-hand.progress.json")
    cases = (
        (acquire_sources.UsageError, lambda *more: _acquire_request(
            made["W"], **({"progress_file": Path(more[1])} if more else {}))),
        (export_package.UsageError, lambda *more: _export_request(
            "--transfer-dir", str(made["W"]), *more)),
        (import_package.UsageError, lambda *more: _import_request(
            package, "--sources-dir", str(made["W"]), *more)),
    )
    for refused, run in cases:
        with pytest.raises(refused) as without:
            run()
        with pytest.raises(refused) as with_file:
            run("--progress-file", by_hand)
        assert str(with_file.value) == str(without.value)
        assert "kept apart" in str(with_file.value)
    assert _tree(tmp_path) == before


# --------------------------------------------------------------------------- E6: CUDA serving
def test_cuda_serving_refused_by_the_rule_names_the_two_folders_and_no_path(tmp_path,
                                                                           monkeypatch):
    """D2, E6: with the workspaces folder the transfer folder set, CUDA inference
    is refused before any candidate is read, no lock file is made, and the words
    say which two folders overlap and where to correct them, naming no path (the
    record of a refusal keeps its words)."""
    pytest.importorskip("fastapi")
    import src.api.main as api
    import src.api.services.training_manager as tm
    from tests.fixtures.serving_lifecycle import (
        StubBuilds,
        checkpoint,
        fake_cuda,
        reload,
        served_workspace,
    )

    for name in ("pipeline", "kg", "_current_data_dir", "_current_checkpoint_path"):
        monkeypatch.setattr(api.app_state, name, None)
    fake_cuda(monkeypatch)
    builds = StubBuilds().install(monkeypatch)
    monkeypatch.setattr(tm, "training_manager", tm.TrainingManager())
    made = _folders(tmp_path, monkeypatch, **W_IS_T)
    workspace = served_workspace(made["X"] / "ws")
    model = checkpoint(workspace, "a")
    before = _digest(made["W"])

    refused = reload(workspace, model, "cuda")

    assert refused.success is False
    assert ("CUDA inference is refused: the GPU lock is not taken in the workspaces folder "
            "while it overlaps the transfer folder set") in refused.message, refused.message
    assert "Settings › Data locations" in refused.message
    assert "Ref: SHEPHERD_WORKSPACES_ROOT, SHEPHERD_TRANSFER_DIR" in refused.message
    assert str(tmp_path) not in refused.message
    assert builds.calls == []
    assert _digest(made["W"]) == before


def test_the_sources_service_checks_before_its_staging_is_made(tmp_path, monkeypatch):
    """D6: the Get keeps its in-process staging mkdir, with the check before it: a
    transfer folder set at the source files folder (G8) refuses the start before
    ``.incoming`` is made there; apart, the folder is given."""
    from src.api.services import source_acquisition

    made = _folders(tmp_path, monkeypatch, **{**APART, "T": "S"})
    before = _digest(tmp_path)
    with pytest.raises(source_acquisition.AcquisitionRefused) as raised:
        source_acquisition._sources_root(None)
    assert str(raised.value).startswith(f"The transfer folder {made['S']} (set, not in effect) "
                                        f"is the source files folder {made['S']} (in effect).")
    assert str(raised.value).endswith("Nothing was started.")
    assert _digest(tmp_path) == before
    _folders(tmp_path / "apart", monkeypatch, **APART)
    assert source_acquisition._sources_root(None) == (tmp_path / "apart" / "S").resolve()


# --------------------------------------------------------------------------- fix round 1
#: The probe of wt/s5's head (2026-12-16) against the one write rule: each test below
#: fails at a34e5836 and passes after the fix, one per finding (F1-F7b).
MOUNTED = [pytest.param(key, other, id=f"{NAME[other]}-mounted-in-{NAME[key]}")
           for key, other in sorted(REFUSED)]


@pytest.mark.parametrize("key, other", MOUNTED)
def test_f1_a_folder_mounted_whole_inside_the_folder_set_for_the_purpose_is_seen(
        tmp_path, monkeypatch, key, other):
    """F1: the source files or transfer folder bind-mounted whole inside the folder
    set for the write's purpose (``K/mnt``, a second path to it) leaves the two
    folders apart, and a write at ``K/mnt/x`` was judged as ``K`` alone, so it was
    written into the protected folder, while the same place reached outside ``K`` or
    through a link was refused. The write's own place is compared too; a write
    beside the mount is still allowed."""
    from src.config import server_settings

    _no_folders(monkeypatch, tmp_path)
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    (mine / "mnt").mkdir(parents=True)
    theirs.mkdir()
    mine, theirs = mine.resolve(), theirs.resolve()
    monkeypatch.setattr(server_settings, "os", _SecondPath({mine / "mnt": theirs}))
    monkeypatch.setenv(VARIABLE[key], str(mine))
    monkeypatch.setenv(VARIABLE[other], str(theirs))
    assert server_settings._set_folder(key, None) == (mine, "in effect")
    assert server_settings._set_folder(other, None) == (theirs, "in effect")
    before = _tree(tmp_path)
    with pytest.raises(server_settings.KeptApart) as raised:
        server_settings.write_apart(key, mine / "mnt" / "x", what="The write")
    assert (raised.value.key, raised.value.other) == (key, other)
    assert str(raised.value).startswith(
        f"The write {mine / 'mnt' / 'x'} lies inside, by another path, "
        f"{server_settings.FIELD_NAMES[other]} {theirs} (in effect).")
    server_settings.write_apart(key, mine / "x", what="The write")
    assert _tree(tmp_path) == before


def test_f1_a_run_directory_on_a_mounted_transfer_folder_is_refused(tmp_path, monkeypatch):
    """F1 at the run directory: the transfer folder mounted at a workspace's
    ``runs/`` is seen only at the run directory, which is compared now even inside
    its workspace (`run_place_apart`), before anything is created."""
    from src.config import server_settings
    from src.utils.checkpoint_paths import claim_run_dir

    made = _folders(tmp_path, monkeypatch, **APART)
    (made["W"] / "demo" / "runs").mkdir()
    monkeypatch.setattr(server_settings, "os",
                        _SecondPath({made["W"] / "demo" / "runs": made["T"]}))
    before = _digest(tmp_path)
    with pytest.raises(ValueError, match=r"^The run directory .+ lies inside, by another "
                                         r"path, the transfer folder"):
        claim_run_dir(made["W"] / "demo" / "runs" / "r", data_dir=made["W"] / "demo")
    assert _digest(tmp_path) == before
    assert (claim_run_dir(made["W"] / "demo" / "r", data_dir=made["W"] / "demo")
            / "checkpoints").is_dir()


def test_f2_train_and_the_trained_demo_refused_by_the_rule_make_no_gpu_lock_file(
        tmp_path, monkeypatch, caplog):
    """F2: `train_model.py --data-dir` and `setup_demo.py --output-dir --train-model`
    naming a place in the transfer folder are refused before the GPU lock is taken,
    so no lock file is made in the workspaces folder and "Nothing was written." holds;
    the lock still comes before everything else (BACKLOG 103, D7)."""
    import logging

    import scripts.setup_demo as setup_demo
    import scripts.train_model as train_model
    from src.utils.gpu_lock import LOCK_FILE_NAME

    made = _folders(tmp_path, monkeypatch, **APART)
    (made["T"] / "pkgws").mkdir()
    monkeypatch.setattr(train_model, "_train_main", lambda args: pytest.fail("trained"))
    monkeypatch.setattr(setup_demo, "_setup", lambda *a: pytest.fail("built"))
    before = _digest(tmp_path)
    with caplog.at_level(logging.ERROR):
        monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--data-dir",
                                          str(made["T"] / "pkgws"), "--device", "cpu"])
        assert train_model.main() == 1
        monkeypatch.setattr(sys, "argv", ["setup_demo.py", "--output-dir",
                                          str(made["T"] / "demo"), "--train-model",
                                          "--device", "cpu"])
        assert setup_demo.main() == 1
    assert not (made["W"] / LOCK_FILE_NAME).exists()
    assert _digest(tmp_path) == before
    said = [r.getMessage() for r in caplog.records]
    assert said[0].startswith(f"train_model: refused: The workspace {made['T'] / 'pkgws'} "
                              "lies inside the transfer folder")
    assert said[1].startswith(f"setup_demo: refused: The workspace {made['T'] / 'demo'} "
                              "lies inside the transfer folder")
    assert all(line.endswith("Nothing was moved or removed. Nothing was written.")
               for line in said)


def _saved_file(made: dict, applied: dict, saved: dict) -> None:
    """The settings file `_no_folders` names, with these applied and saved values."""
    Path(os.environ["SHEPHERD_SETTINGS_FILE"]).write_text(json.dumps({
        "format": "shepherd-deployment-settings/1", "applied": applied, "saved": saved}))


def test_f3_an_apply_makes_no_gpu_lock_file_where_the_rule_refuses_it(tmp_path, monkeypatch):
    """F3: with the workspaces folder at the transfer folder set, an Apply of the
    registry (which fixes nothing there) took the GPU lock file under that folder
    itself, making it where every GPU taker refuses it. It probes it instead: free,
    nothing is made and the registry is applied; held, the registry waits."""
    from src.utils import settings_store
    from src.utils.gpu_lock import LOCK_FILE_NAME, GpuLock

    made = _folders(tmp_path, monkeypatch, W="W", T="W")  # the registry from the file
    (made["X"] / "R2").mkdir()
    _saved_file(made, {}, {R: str(made["X"] / "R2")})
    before = _digest(made["W"])
    done = settings_store.apply_saved(keys=[R])
    assert done.applied_keys == (R,), done
    assert not (made["W"] / LOCK_FILE_NAME).exists()
    assert _digest(made["W"]) == before

    _saved_file(made, {}, {R: str(made["X"] / "R2")})
    lock = GpuLock(made["W"] / LOCK_FILE_NAME, job_type="training", command="by hand")
    with lock.acquire():  # a holder from before (made by the test)
        waited = settings_store.apply_saved(keys=[R])
    assert waited.applied_keys == () and R in waited.pending_reasons, waited
    assert "GPU lock" in waited.pending_reasons[R]


def test_f4_create_suggested_folder_is_refused_where_the_save_after_it_would_be(
        tmp_path, monkeypatch):
    """F4 (G11): a transfer folder saved at ``~/SHEPHERD-data`` but not applied yet,
    or applied there and overridden at start, refuses the Save of the suggested
    workspaces folder; Create suggested folder made it all the same, leaving an
    empty folder. It is refused first, in the Save's words; with the transfer folder
    elsewhere everywhere, it is made."""
    pytest.importorskip("gradio")
    from src.webui.components.data_locations import create_folder

    made = _folders(tmp_path, monkeypatch)
    home = tmp_path / "home"
    data = home / "SHEPHERD-data"
    data.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    elsewhere = str(made["T"])
    for applied, at_start in ((elsewhere, None), (str(data), elsewhere)):
        _saved_file(made, {T: applied}, {T: str(data)})
        if at_start:
            monkeypatch.setenv(VARIABLE[T], at_start)
        before = _digest(tmp_path)
        path, said = create_folder(W)
        assert path is None
        assert said.startswith(f"the workspaces folder {data.resolve() / 'workspaces'} lies "
                               f"inside the transfer folder {data.resolve()}."), said
        assert _digest(tmp_path) == before
    _saved_file(made, {T: elsewhere}, {T: elsewhere})
    path, said = create_folder(W)
    assert path is not None and path.is_dir()


def test_f5_a_refused_export_start_removes_no_leftover_staging(tmp_path, monkeypatch):
    """F5: an ended export's staging left in the transfer folder was removed by the
    sweep before the start's check refused the export. The sweep keeps the write
    rule: in a transfer folder inside a source files folder set, it removes nothing;
    apart, it removes the leftover."""
    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    records = tmp_path / "records"
    manager.open_records(records)

    def leftover(transfer: Path) -> Path:
        job_id = manager.new_job_id("package_export")
        staging = transfer / ".incoming" / job_id
        staging.mkdir(parents=True)
        (staging / "partial.bin").write_bytes(b"half")
        tm._write_record(tm._record_path(records, job_id), {
            "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": "package_export",
            "resource": tm.DATA, "owner_pid": os.getpid(),
            "owner_identity": tm._process_identity(os.getpid()), "pid": None,
            "started": "2026-12-16T00:00:00Z", "inputs": {"transfer_dir": str(transfer)},
            "status": "failed", "owned_paths": [str(staging)]})
        return staging

    made = _folders(tmp_path / "site", monkeypatch, W="W", T="T")
    monkeypatch.setenv(VARIABLE[S], str((tmp_path / "site").resolve()))  # the site's top
    staging = leftover(made["T"])
    before = _digest(tmp_path / "site")
    assert manager.remove_leftovers("package_export") == 0
    assert _digest(tmp_path / "site") == before
    monkeypatch.delenv(VARIABLE[S])
    assert manager.remove_leftovers("package_export") == 1
    assert not staging.exists()
    with pytest.raises(ValueError, match="whose staging is swept"):
        manager.remove_leftovers("build")


def test_f6_a_workspace_named_by_its_path_that_holds_the_source_files_folder_takes_nothing(
        tmp_path, monkeypatch):
    """F6: a workspace named by its path is judged by its own directory. With the
    source files folder inside it, a run there was refused, but its gene fixture and
    an evaluation record beside its checkpoint were written (`measure_scorer.py
    --record`, the registration); now each is refused, in the same words, and with
    the source files folder elsewhere the workspace takes them."""
    from types import SimpleNamespace

    import scripts.measure_scorer as measure_scorer
    from src.config.model_types import ENCODER_KINDS
    from src.evaluation.registration import RegistrationRefused, register_report
    from src.kg.artifacts import MANIFEST_FILENAME
    from src.kg.task_fixture import FIXTURE_SPLITS, TaskFixtureError, publish_gene_fixture
    from src.utils.checkpoint_paths import propose_run_dir
    from tests.fixtures.report_store import store_report
    from tests.unit.test_evaluation_sidecar import registered_report

    made = _folders(tmp_path, monkeypatch, **{**APART, "S": "X/ws/sources"})
    ws = made["X"] / "ws"
    (ws / "sources").mkdir(parents=True)
    (ws / MANIFEST_FILENAME).write_text("{}")  # a workspace holds its manifest (F10)
    checkpoint = ws / "runs" / ENCODER_KINDS[0] / "r1" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"the weights")
    report = registered_report()
    import hashlib

    report["manifest"]["artifact_digests"]["checkpoint"] = hashlib.sha256(
        b"the weights").hexdigest()
    stored = store_report(made["R"], report)
    words = f"The workspace {ws} contains the source files folder {ws / 'sources'} (in effect)."
    before = _digest(made["X"])
    with pytest.raises(ValueError) as run:
        propose_run_dir(ws, ENCODER_KINDS[0])
    with pytest.raises(TaskFixtureError) as fixture:
        publish_gene_fixture(ws, {split: [] for split in FIXTURE_SPLITS}, {})
    with pytest.raises(ValueError) as record:  # measure_scorer --record, before the lock
        measure_scorer._refuse_a_record_kept_apart(SimpleNamespace(record=True,
                                                                   checkpoint=str(checkpoint)))
    with pytest.raises(RegistrationRefused) as registered:
        register_report(stored, checkpoint=checkpoint, registered_at="2026-12-16T00:00:00Z")
    for raised in (run, fixture, record, registered):
        assert words in str(raised.value), str(raised.value)
    assert _digest(made["X"]) == before

    monkeypatch.delenv(VARIABLE[S])
    assert publish_gene_fixture(ws, {split: [] for split in FIXTURE_SPLITS}, {})["files"]
    assert register_report(stored, checkpoint=checkpoint,
                           registered_at="2026-12-16T00:00:00Z").outcome == "registered"


def test_f7b_a_usage_entry_the_rule_refuses_is_said_in_its_own_words(tmp_path, monkeypatch):
    """F7b: a registration whose usage entry the write rule refused said
    "…not written: RegistryRefused: … Nothing was written.. The record …": the class's
    name and a doubled stop. Its own words now, ended once (an OS error keeps its
    type, as before)."""
    import src.evaluation.registration as registration
    from src.evaluation.cohort_registry import RegistryRefused
    from src.evaluation.registration import register_report
    from tests.fixtures.report_store import store_report
    from tests.unit.test_evaluation_sidecar import registered_report

    def refused(*args, **kwargs):
        raise RegistryRefused("The report store /r would be written in the results registry. "
                              "Nothing was written.")

    made = _folders(tmp_path, monkeypatch, **APART)
    monkeypatch.setattr(registration, "record_registration", refused)
    report = registered_report()
    import hashlib

    report["manifest"]["artifact_digests"]["checkpoint"] = hashlib.sha256(b"w").hexdigest()
    checkpoint = made["X"] / "ws" / "runs" / "gatv2" / "r1" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"w")
    result = register_report(store_report(made["R"], report), checkpoint=checkpoint,
                             registered_at="2026-12-16T00:00:00Z")
    assert result.outcome == "registered"
    assert result.usage_history_problem == (
        "the usage history was not written: The report store /r would be written in the "
        f"results registry. Nothing was written. The record in {result.ledger_path} stands")


def test_f7b_test_register_shows_a_usage_entry_not_written(monkeypatch):
    """F7b on the page: Register done with its usage entry not written showed the
    saved toast alone, dropping the note; the note now stays under Register, as a
    warning, beside the toast. Done without a note stays a toast alone."""
    pytest.importorskip("gradio")
    from src.webui.components import test_page as tp
    from tests.unit.test_webui_test_page import _named, _page_component, gradio_request

    announced = []
    monkeypatch.setattr(tp.notify, "announce", lambda event: announced.append(event.kind))
    demo, _ctx, _registry = _page_component()
    note = ("Registered as record 1. The usage history was not written: The report store "
            "would be written in the results registry. Nothing was written. The record in "
            "/w/evaluations.json stands.")
    monkeypatch.setattr(tp, "register_selected", lambda *a: (True, note))
    shown = _named(demo, "_on_register").fn({}, {}, {}, None, "r", gradio_request())
    assert "The usage history was not written" in shown and "▲" in shown, shown
    monkeypatch.setattr(tp, "register_selected", lambda *a: (True, "Registered as record 2."))
    assert _named(demo, "_on_register").fn({}, {}, {}, None, "r", gradio_request()) == ""
    assert announced == [tp.notify.SAVED, tp.notify.SAVED]


# --------------------------------------------------------------------------- fix round 2
#: The second probe of wt/s5's head (2026-12-16) against the one write rule: each test
#: below fails at 9762cb79 and passes after the fix, one per finding (F8-F11).
def _dotdot(link: Path, name: str) -> str:
    """``<link>/../<name>``, as an operator types it: a ``..`` after a link, which
    the system reads as the link's parent."""
    return f"{link}{os.sep}..{os.sep}{name}"


def test_f8_a_dotdot_after_a_link_is_compared_where_the_system_writes(tmp_path, monkeypatch):
    """F8: ``X/lnk/../x``, ``lnk`` a link to ``T/inner``, is written at ``T/x``; the
    check folded ``lnk/..`` away first and compared ``X/x``, so a build, the demo,
    training, the fixture and the service wrote into the transfer (or source files)
    folder, a run directory left its workspace that way, and ``--record`` was refused
    only after the measurement, while Settings refused the same value. Each is
    refused now, before anything is made, as the same place given plainly is; a
    ``..`` after a link to an unprotected folder is still allowed."""
    from types import SimpleNamespace

    import scripts.measure_scorer as measure_scorer
    import scripts.setup_demo as setup_demo
    import scripts.train_model as train_model
    from src.config import server_settings
    from src.utils.checkpoint_paths import claim_run_dir, run_file_apart

    made = _folders(tmp_path, monkeypatch, **APART)
    for folder in ("T/inner", "S/inner", "T/pkgws", "X/src/inner"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (made["X"] / "lnk").symlink_to(made["T"] / "inner")
    (made["X"] / "slnk").symlink_to(made["S"] / "inner")
    (made["X"] / "olnk").symlink_to(made["X"] / "src" / "inner")
    (made["W"] / "demo" / "lnk").symlink_to(made["T"] / "inner")
    monkeypatch.setattr(train_model, "_train_main", lambda args: pytest.fail("trained"))
    monkeypatch.setattr(setup_demo, "_setup", lambda *a: pytest.fail("built"))
    lnk, slnk = made["X"] / "lnk", made["X"] / "slnk"
    before = _digest(tmp_path)
    with pytest.raises(server_settings.KeptApart, match="lies inside the transfer folder"):
        server_settings.write_apart(W, _dotdot(lnk, "x"), what="The workspace")
    with pytest.raises(server_settings.KeptApart, match="lies inside the source files folder"):
        server_settings.write_apart(W, _dotdot(slnk, "x"), what="The workspace")
    # Settings refuses the same value, and so does the Save's own comparison.
    with pytest.raises(server_settings.DirectoryRefused, match="inside the transfer folder"):
        server_settings.check_data_location(W, _dotdot(lnk, "pkgws"),
                                            beside=server_settings.apart_values(W))
    with pytest.raises(server_settings.DirectoryRefused, match="inside the transfer folder"):
        server_settings.save_apart(W, _dotdot(lnk, "x"))
    with pytest.raises(ValueError, match="transfer folder|outside the workspace"):
        claim_run_dir(_dotdot(made["W"] / "demo" / "lnk", "myrun"), data_dir=made["W"] / "demo")
    ledger = Path(_dotdot(lnk, "pkgws")) / "runs" / "gatv2" / "r" / "checkpoints" / "x.json"
    with pytest.raises(server_settings.KeptApart, match="lies inside the transfer folder"):
        run_file_apart(ledger, what="The evaluation record")
    with pytest.raises(ValueError, match="lies inside the transfer folder"):
        measure_scorer._refuse_a_record_kept_apart(SimpleNamespace(
            record=True, checkpoint=str(ledger.with_name("best.pt"))))
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--data-dir",
                                      _dotdot(lnk, "pkgws"), "--device", "cpu"])
    assert train_model.main() == 1
    monkeypatch.setattr(sys, "argv", ["setup_demo.py", "--output-dir", _dotdot(lnk, "demo"),
                                      "--train-model", "--device", "cpu"])
    assert setup_demo.main() == 1
    assert _digest(tmp_path) == before
    server_settings.write_apart(W, _dotdot(made["X"] / "olnk", "y"), what="The workspace")


def test_f9_a_folder_mounted_whole_where_a_cohort_keeps_its_source_copy_is_seen(
        tmp_path, monkeypatch):
    """F9 at the cohort registry: a supplied version keeps its source copy in
    ``sources/`` first, and the check of ``versions/`` alone took the copy into a
    transfer folder mounted whole at ``R/sources``. The copy's own place is compared
    now, before anything is written; apart, the version is committed."""
    from src.config import server_settings
    from src.evaluation.cohort_registry import RegistryRefused, commit_import, prepare_import
    from tests.fixtures.registered_cohort import ROLE, build_registered_cohort

    fixture = build_registered_cohort(tmp_path / "fixture")
    made = _folders(tmp_path / "site", monkeypatch, **APART)
    plan = prepare_import(made["R"], fixture.data_dir, fixture.source, "sup-1", ROLE, "keep")
    monkeypatch.setattr(server_settings, "os", _SecondPath({made["R"] / "sources": made["T"]}))
    before = _digest(tmp_path / "site")
    with pytest.raises(RegistryRefused) as raised:
        commit_import(plan, made["R"], plan.preview_id)
    assert str(raised.value).startswith(
        f"The cohort's source copy {made['R'] / 'sources'}"), str(raised.value)
    assert "lies inside, by another path, the transfer folder" in str(raised.value)
    assert str(raised.value).endswith("Nothing was written.")
    assert _digest(tmp_path / "site") == before
    monkeypatch.setattr(server_settings, "os", os)
    assert commit_import(plan, made["R"], plan.preview_id).directory.name == "sup-1"
    assert (made["R"] / "sources" / f"{plan.source_sha256}.json").is_file()


def test_f9_a_folder_mounted_whole_at_the_registry_s_versions_takes_no_test_results(
        tmp_path, monkeypatch):
    """F9 at an import's test results: the staging ``R/.incoming/<job>`` was compared,
    and the commit then renames a version into ``R/versions``, where a transfer folder
    mounted whole was not seen before anything of the import was published.
    ``versions/`` is compared with the staging, before it is made; apart, the staging
    is made and removed."""
    from src.config import server_settings
    from src.evaluation import package_results
    from src.evaluation.cohort_registry import RegistryRefused

    made = _folders(tmp_path, monkeypatch, **APART)
    monkeypatch.setattr(server_settings, "os", _SecondPath({made["R"] / "versions": made["T"]}))
    before = _digest(tmp_path)
    with pytest.raises(RegistryRefused, match=r"^The test results' versions .+ is, by another "
                       r"path, the transfer folder .+ Nothing was written\.$"):
        with package_results.owned_staging(made["R"], "package_import-1"):
            pass
    assert _digest(tmp_path) == before
    monkeypatch.setattr(server_settings, "os", os)
    with package_results.owned_staging(made["R"], "package_import-1") as staging:
        assert staging.is_dir()
    assert not staging.exists()


def test_f9_a_folder_mounted_whole_where_the_source_store_writes_is_seen(tmp_path,
                                                                         monkeypatch):
    """F9 at the source store: checked at its root only, a transfer folder mounted
    whole at ``S/hpo`` (or at ``S/.incoming``) took the file's claim and its folder
    before the rename failed. The job's staging and each role's folder are compared
    before anything is made, and the digest folder at the publish; apart, the file is
    kept."""
    from src.config import server_settings
    from src.config.server_settings import KeptApart
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire

    made = _folders(tmp_path, monkeypatch, **APART)
    given = made["X"] / "hp.obo"
    given.write_bytes((REPO / "tests" / "fixtures" / "sources" / "hp.obo").read_bytes())
    item = AcquireItem(role="hpo", method="server_file", path=given)
    job = "sources-20261216-000000-a1a1a1"
    before = _digest(tmp_path)
    for mounted in (made["S"] / "hpo", made["S"] / ".incoming"):
        monkeypatch.setattr(server_settings, "os", _SecondPath({mounted: made["T"]}))
        with pytest.raises(KeptApart, match="(is|lies inside), by another path, the transfer"):
            acquire(made["S"], [item], job_id=job, policy=None)
        assert _digest(tmp_path) == before
    digest = "a" * 64
    monkeypatch.setattr(server_settings, "os",
                        _SecondPath({made["S"] / "hpo" / digest: made["T"]}))
    receipt = source_store.Receipt(
        role="hpo", sha256=digest, size_bytes=1, filename="hp.obo", declared_version=None,
        verification="buildable", method="server_file", locator=None, resolved=(),
        counts={}, acquired_at="2026-12-16T00:00:00Z", job_id=job)
    with pytest.raises(source_store.SourceRefused, match="is, by another path, the transfer"):
        source_store.publish(made["S"], "hpo", given, receipt)
    assert _digest(tmp_path) == before
    import scripts.acquire_sources as acquire_sources  # the command says it, exit 2

    monkeypatch.setattr(server_settings, "os", _SecondPath({made["S"] / "hpo": made["T"]}))
    assert acquire_sources.main(["--sources-dir", str(made["S"]), f"hpo={given}"]) == 2
    assert _digest(tmp_path) == before
    monkeypatch.setattr(server_settings, "os", os)
    (kept,) = acquire(made["S"], [item], job_id=job, policy=None)
    assert kept.kept, kept


def test_f9_a_folder_mounted_whole_where_an_export_stages_is_seen(tmp_path, monkeypatch):
    """F9 at the package writer: the export checked the transfer folder, then staged
    in ``T/.incoming/<job_id>``, so a source files folder mounted whole at
    ``T/.incoming`` took the staging. The staging is compared too, before anything is
    read or made; apart, the export goes on to its own checks (the drive's)."""
    from src.config import server_settings
    from src.evaluation.package_transfer import ExportRequest, TransferRefused, export_package

    made = _folders(tmp_path, monkeypatch, **APART)
    request = ExportRequest(transfer_dir=made["T"], device=0, name="p", contents="workspace",
                            workspace_dir=made["X"] / "ws", workspace_name="ws",
                            fingerprint="a" * 64, runs=(), model=None, sources_dir=None,
                            sources={}, job_id="package_export-1")
    monkeypatch.setattr(server_settings, "os", _SecondPath({made["T"] / ".incoming": made["S"]}))
    before = _digest(tmp_path)
    with pytest.raises(TransferRefused) as raised:
        export_package(request, progress=None)
    assert (raised.value.reason, raised.value.stage) == ("kept_apart", "checking")
    assert raised.value.words.startswith(
        f"The package's staging {made['T'] / '.incoming' / 'package_export-1'} lies inside, "
        f"by another path, the source files folder {made['S']}"), raised.value.words
    assert _digest(tmp_path) == before
    monkeypatch.setattr(server_settings, "os", os)
    with pytest.raises(TransferRefused) as raised:
        export_package(request, progress=None)
    assert raised.value.reason == "drive_gone"  # past the rule


def test_f9_the_sources_service_compares_its_staging_and_role_folders(tmp_path, monkeypatch):
    """F9 through the Get: the service made the staging in ``S/.incoming`` after
    comparing the source files folder alone, and its child, which the runner proves
    it started, keeps the places it was given. The staging and each role's folder
    are compared in the start's one reading, before the staging is made; apart, the
    job starts."""
    from src.api.services import source_acquisition
    from src.config import server_settings

    made = _folders(tmp_path, monkeypatch, **APART)
    intake = made["X"] / "intake"
    intake.mkdir()
    (intake / "hp.obo").write_bytes((REPO / "tests" / "fixtures" / "sources" / "hp.obo")
                                    .read_bytes())
    monkeypatch.setenv(VARIABLE[INTAKE], str(intake))
    started = []
    monkeypatch.setattr(source_acquisition.training_manager, "start_data_job",
                        lambda *a, **k: started.append(k) or {"success": True})
    items = [source_acquisition.RequestItem(role="hpo", method="server_file",
                                            intake_name="hp.obo")]
    before = _digest(tmp_path)
    for mounted in (made["S"] / ".incoming", made["S"] / "hpo"):
        monkeypatch.setattr(server_settings, "os", _SecondPath({mounted: made["T"]}))
        result = source_acquisition._start(items)
        assert result["success"] is False, result
        assert "lies inside, by another path, the transfer folder" in result["error"] or \
            "is, by another path, the transfer folder" in result["error"], result["error"]
        assert result["error"].endswith("Nothing was started.")
        assert _digest(tmp_path) == before
    assert started == []
    monkeypatch.setattr(server_settings, "os", os)
    assert source_acquisition._start(items)["success"] is True
    assert len(started) == 1


def test_f9_a_data_job_s_places_below_its_folders_are_compared_at_its_start(tmp_path,
                                                                            monkeypatch):
    """F9 at the runner: `start_data_job` compared a data job's folders only, and its
    child, which the runner proves it started, keeps the places it was given, so a
    folder mounted whole below one of them was written by the job. The owned paths
    (its staging) and the places the caller names are compared too, before the
    record and the child; apart, the job starts."""
    import src.api.services.training_manager as tm
    from src.config import server_settings

    manager = tm.TrainingManager()
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    reached = []
    monkeypatch.setattr(manager, "_data_start_locked", lambda *a: reached.append(a[1]) or "")
    made = _folders(tmp_path, monkeypatch, **APART)
    run = made["W"] / "demo" / "runs" / "gatv2" / "r"
    monkeypatch.setattr(server_settings, "os", _SecondPath({
        made["T"] / ".incoming": made["S"], made["W"] / "demo" / "runs": made["T"]}))
    export_id = manager.new_job_id("package_export")
    result = manager.start_data_job(
        "package_export", job_id=export_id, args=[], inputs={},
        owned_paths=[made["T"] / ".incoming" / export_id], folders={T: made["T"]})
    assert result["success"] is False, result
    assert "lies inside, by another path, the source files folder" in result["error"]
    assert reached == []
    import_id = manager.new_job_id("package_import")
    result = manager.start_data_job(
        "package_import", job_id=import_id, args=[], inputs={},
        owned_paths=[made["W"] / "demo" / ".incoming" / import_id], folders={W: made["W"]},
        writes=[(W, run, "The run")])
    assert result["success"] is False, result
    assert result["error"].startswith(f"The run {run} lies inside, by another path, the "
                                      f"transfer folder {made['T']}"), result["error"]
    assert result["error"].endswith("Nothing was started.")
    assert reached == []
    monkeypatch.setattr(server_settings, "os", os)
    assert manager.start_data_job(
        "package_import", job_id=manager.new_job_id("package_import"), args=[], inputs={},
        owned_paths=[], folders={W: made["W"]}, writes=[(W, run, "The run")])["success"]
    assert len(reached) == 1


def test_f10_a_run_copied_out_of_its_workspace_takes_its_evaluation_record(tmp_path,
                                                                           monkeypatch):
    """F10: the folder above a run layout was judged as a workspace by its shape, so a
    run copied to ``X/runs/...``, with the source files folder at ``X/sources``, was
    refused its evaluation record by ``measure_scorer.py --record`` and
    `register_report`, though the record lies apart from it and ``X`` is no
    workspace. A folder is a workspace when it holds its manifest: then it is judged
    as one (F6), else the record by its own place."""
    import hashlib
    from types import SimpleNamespace

    import scripts.measure_scorer as measure_scorer
    from src.config.model_types import ENCODER_KINDS
    from src.evaluation.registration import RegistrationRefused, register_report
    from src.kg.artifacts import MANIFEST_FILENAME
    from tests.fixtures.report_store import store_report
    from tests.unit.test_evaluation_sidecar import registered_report

    made = _folders(tmp_path, monkeypatch, **{**APART, "S": "X/sources"})
    (made["X"] / "sources").mkdir()
    checkpoint = made["X"] / "runs" / ENCODER_KINDS[0] / "r1" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"the weights")
    report = registered_report()
    report["manifest"]["artifact_digests"]["checkpoint"] = hashlib.sha256(
        b"the weights").hexdigest()
    stored = store_report(made["R"], report)
    measured = SimpleNamespace(record=True, checkpoint=str(checkpoint))
    (made["X"] / MANIFEST_FILENAME).write_text("{}")  # X a workspace: judged as one (F6)
    before = _digest(made["X"])
    with pytest.raises(ValueError, match="The workspace .+ contains the source files folder"):
        measure_scorer._refuse_a_record_kept_apart(measured)
    with pytest.raises(RegistrationRefused, match="contains the source files folder"):
        register_report(stored, checkpoint=checkpoint, registered_at="2026-12-16T00:00:00Z")
    assert _digest(made["X"]) == before
    (made["X"] / MANIFEST_FILENAME).unlink()  # X no workspace: the record by its place
    measure_scorer._refuse_a_record_kept_apart(measured)
    assert register_report(stored, checkpoint=checkpoint,
                           registered_at="2026-12-16T00:00:00Z").outcome == "registered"
    from src.utils.checkpoint_paths import WORKSPACE_MANIFEST  # the name, in a lower layer

    assert WORKSPACE_MANIFEST == MANIFEST_FILENAME


def test_f11_an_export_the_rule_refuses_removes_no_leftover_staging(tmp_path, monkeypatch):
    """F11: the sweep of ended exports' staging ran before the start's comparison of
    its folders, so an export refused for its registry (the source files folder set
    at the registry) still removed an ended export's staging in the transfer folder.
    The comparison comes first now: refused, "Nothing was started.", nothing removed.
    A start that passes it sweeps first, as before (SPEC B.1 step 3)."""
    import src.api.services.packages as packages
    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    records = tmp_path / "records"
    manager.open_records(records)
    monkeypatch.setattr(packages, "training_manager", manager)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    made = _folders(tmp_path / "site", monkeypatch, **{**APART, "S": "R"})
    job_id = manager.new_job_id("package_export")
    staging = made["T"] / ".incoming" / job_id
    staging.mkdir(parents=True)
    (staging / "partial.bin").write_bytes(b"half")
    tm._write_record(tm._record_path(records, job_id), {
        "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": "package_export",
        "resource": tm.DATA, "owner_pid": os.getpid(),
        "owner_identity": tm._process_identity(os.getpid()), "pid": None,
        "started": "2026-12-16T00:00:00Z", "inputs": {"transfer_dir": str(made["T"])},
        "status": "failed", "owned_paths": [str(staging)]})
    form = packages.ExportForm("demo", "pkg2", False,
                               model=packages.ModelChoice("demo", "gatv2/r/last.pt"),
                               include_ancestors=True, include_results=True)
    before = _digest(tmp_path / "site")
    result = packages.start_export(form)
    assert result["success"] is False, result
    assert staging.exists() and _digest(tmp_path / "site") == before, "the sweep removed it"
    assert result["error"].startswith(
        f"The source files folder {made['R']} (set, not in effect) is the results registry "
        f"{made['R']}"), result["error"]
    assert result["error"].endswith("Nothing was started.")
    monkeypatch.delenv(VARIABLE[S])
    assert packages.start_export(form)["success"] is False  # the model is not listed
    assert not staging.exists()  # past the rule, the sweep comes first, as before


# --------------------------------------------------------------------------- probe 3
def test_f12_a_run_directory_climbing_out_of_its_workspace_is_judged_by_its_place(
        tmp_path, monkeypatch):
    """F12: ``<workspace>/../run2``, and ``../run3`` from inside the workspace, name a
    place outside it as plainly as ``<parent>/run2`` does. Fix round 2 kept the ``..``
    in the "given under the workspace" test too, so both were refused, with words that
    told the operator to give a run directory outside the workspace. A ``..`` after a
    link out of the workspace still takes a run directory given under it outside, and
    stays refused (F8)."""
    from src.utils.checkpoint_paths import claim_run_dir, run_dir_outside

    made = _folders(tmp_path, monkeypatch, **APART)
    ws = made["W"] / "demo"
    (made["X"] / "src" / "inner").mkdir()
    (ws / "olnk").symlink_to(made["X"] / "src" / "inner")
    assert run_dir_outside(_dotdot(ws, "run2"), ws) is None
    monkeypatch.chdir(ws)
    assert run_dir_outside(os.path.join(os.pardir, "run3"), ws) is None
    run = claim_run_dir(_dotdot(ws, "run2"), data_dir=ws)
    assert Path(run).resolve() == made["W"] / "run2" and (Path(run) / "checkpoints").is_dir()
    reason = run_dir_outside(_dotdot(ws / "olnk", "myrun"), ws)
    assert reason is not None and "resolves outside the workspace" in reason


# --------------------------------------------------------------------------- BACKLOG 120
@pytest.mark.parametrize("cause", ["EMFILE", "EIO", "EACCES", "not JSON"])
def test_a_folder_saved_in_a_file_that_cannot_be_read_is_not_known_and_refuses(
        tmp_path, monkeypatch, caplog, cause):
    """BACKLOG 120, fix round 1, F1 (the probe of wt/s120, 2026-12-19): with the
    workspaces folder W and the source files folder S saved in Settings, and the
    settings file not read (a read the system refused, or content that is not JSON),
    the rule took the folders saved there for none: ``--sources-dir W/in`` and a write
    of ``W/in/hpo`` for the source files folder, a workspace written in S, the Save's
    check of Create suggested folder and the GPU lock under a workspaces folder set at
    start inside S all went ahead, where with the file read each is refused. A folder
    that would come from a file that cannot be read is not known, never nothing set
    (only an absent file is): what must be compared with it is refused, in the file's
    problem, the class's words and next step for a refused read, never the system's
    text, which is in the service log; nothing is written. The cause gone, the same
    calls meet the rule itself, with no file rewritten; an absent file is nothing
    saved."""
    import errno
    import logging

    from src.config import server_settings
    from src.utils import gpu_lock
    from tests.fixtures.refused_reads import CLASSES, RefusedReads, rewrite

    made = _folders(tmp_path, monkeypatch)
    inside = made["W"] / "in"
    inside.mkdir()
    settings = Path(os.environ["SHEPHERD_SETTINGS_FILE"])
    _saved_file(made, {W: str(made["W"]), S: str(made["S"])},
                {W: str(made["W"]), S: str(made["S"])})
    marker = f"S120_SYNTHETIC_APART_{cause.replace(' ', '_')}"
    calls = {
        "command": lambda: server_settings.command_folders_apart(
            {S: inside}, flags={S: "--sources-dir"}),
        "write": lambda: server_settings.write_apart(S, inside / "hpo",
                                                     what="The hpo files' folder"),
        "workspace": lambda: server_settings.write_apart(W, made["S"] / "ws",
                                                         what="The workspace"),
        "save": lambda: server_settings.save_apart(S, made["W"] / "in-src"),
    }
    readable = settings.read_bytes()
    if cause == "not JSON":
        settings.write_text("{not json")
        words, step, refused_by = "it is not valid JSON", "Fix it in Settings", None
    else:
        rewrite(settings)  # Settings' write: a cold cache
        fault = RefusedReads(monkeypatch, settings, getattr(errno, cause), marker)
        refused_by = CLASSES[cause]
        words, step = {"too_many_open_files": ("the server has too many open files",
                                               "check the open-file limit"),
                       "other": ("the system could not read it", "check the service log"),
                       "permission": ("permission to read it is denied",
                                      "check the file's permissions")}[refused_by]

    def tree() -> dict:  # `_digest` but the settings file, whose read may be refused
        return {str(p.relative_to(tmp_path)): (p.read_bytes() if p.is_file() else None)
                for p in sorted(tmp_path.rglob("*")) if p != settings}

    before = tree()
    said = {}
    with caplog.at_level(logging.WARNING):
        for name, call in calls.items():
            with pytest.raises(server_settings.DirectoryRefused) as raised:
                call()
            said[name] = str(raised.value)
            assert getattr(raised.value, "refused_by_system", "?") == refused_by, name
        # The GPU lock under a workspaces folder set at start, compared with the source
        # files folder saved: not known, so not made, said by the read's class.
        monkeypatch.setenv(VARIABLE[W], str(made["X"]))
        state = gpu_lock.lock_state()
        with pytest.raises(gpu_lock.GpuLockMisconfigured):
            gpu_lock.take_gpu_lock("training", "test_write_rule")
        monkeypatch.delenv(VARIABLE[W])
    assert tree() == before
    assert said["command"].startswith(
        f"the source files folder {inside} (--sources-dir) cannot be checked against the "
        f"workspaces folder, so it is not used: The saved settings file {settings} cannot be "
        f"read ({words}"), said["command"]
    assert said["write"].startswith(f"The hpo files' folder {inside / 'hpo'} cannot be checked "
                                    "against the source files folder, so it is not written: ")
    assert said["workspace"].startswith(f"The workspace {made['S'] / 'ws'} cannot be checked "
                                        "against the workspaces folder, so it is not written: ")
    assert said["save"].startswith(f"the source files folder {made['W'] / 'in-src'} cannot be "
                                   "checked against the workspaces folder, so it is not made: ")
    assert all(f"({words}" in text and step in text for text in said.values()), said
    # Every class, a permission refusal too (fix round 2, G5: it was given no class here).
    assert (state["configured"], state["refused_by_system"]) == (False, refused_by)
    assert state["problem"].startswith(
        f"The GPU lock {made['X'].resolve() / gpu_lock.LOCK_FILE_NAME} cannot be checked "
        "against the source files folder, so it is not written: ")
    assert not (made["X"] / gpu_lock.LOCK_FILE_NAME).exists()
    shown = json.dumps({**said, "state": state})
    assert [text for text in (marker, "Errno", "OSError") if text in shown] == []
    if cause != "not JSON":
        assert marker in caplog.text, "the system's text is in the service log"
        fault.armed = False
    else:
        settings.write_bytes(readable)
    for name, call in calls.items():
        with pytest.raises(server_settings.DirectoryRefused) as raised:
            call()
        assert not isinstance(raised.value, server_settings.ApartNotKnown), name
        assert "lies inside" in str(raised.value), (name, str(raised.value))
    settings.unlink()  # an absent file is nothing saved
    for name in ("command", "write", "workspace", "save"):
        calls[name]()
