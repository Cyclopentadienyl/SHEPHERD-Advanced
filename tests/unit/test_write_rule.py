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
        folder.mkdir()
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
        "(Ref: SHEPHERD_WORKSPACES_ROOT, SHEPHERD_TRANSFER_DIR; a variable set at start wins "
        "over Settings). Nothing was moved or removed.")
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
