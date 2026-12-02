"""
What the retired browser receiver left, removed at the service's start
======================================================================
The owner's rule of 2026-12-01 retired the browser upload path, and with it the
receiver's own sweep, which ran only when a file was sent into a folder
(`src.api.services.retired_uploads`). These tests pin the startup sweep that
takes its place: the receiver's own ``.incoming/up-*`` entries older than a day
in the source files folder and the results registry in effect go, a case
file's directory with the user's file in it included; a job's staging, a
younger entry, any other name, a link's target and an ``.incoming`` that is a
link are left; the lifespan runs it after the saved settings are applied, over
the folders in effect then and those in effect before (a pending change the
start applies leaves no leftover in the folder it moves away from, both folders
set and either or both pending, each folder swept once), and a start never fails
on it.

Module: tests/unit/test_retired_uploads.py
"""
from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path

import pytest

from src.api.services import retired_uploads

DAY = retired_uploads.LEFT_AFTER_SECONDS
UP = "up-" + "0123456789abcdef" * 2
UP2 = "up-" + "fedcba9876543210" * 2
UP3 = "up-" + "00112233445566778899aabbccddeeff"


def _aged(path: Path, seconds: float) -> Path:
    """`path`'s times set `seconds` into the past (a link's own, never its target's)."""
    then = time.time() - seconds
    os.utime(path, (then, then), follow_symlinks=False)
    return path


def _folder(root: Path) -> Path:
    """A folder as the receiver and the job runner left it: a role's sent file and a
    part file a day and more old, a case file's directory holding the user's file, a
    younger sent file, a job's staging, and a user's file with an up-like name."""
    incoming = root / ".incoming"
    incoming.mkdir(parents=True)
    (incoming / UP).write_bytes(b"format-version: 1.2\n")
    (incoming / f"{UP2}.part").write_bytes(b"half")
    case = incoming / UP3
    case.mkdir()
    (case / "clinic-cases.json").write_text('{"format": "shepherd-cases/1"}')
    for entry in (incoming / UP, incoming / f"{UP2}.part", case / "clinic-cases.json", case):
        _aged(entry, DAY + 60)
    young = "up-" + "ab" * 16
    (incoming / young).write_bytes(b"sent an hour ago")
    _aged(incoming / young, 3600)
    job = incoming / "sources-20261129-074500-abcdef"
    job.mkdir()
    (job / "mondo.obo").write_bytes(b"the job's own")
    _aged(job, DAY * 3)
    (incoming / "up-notes.txt").write_text("a user's file")
    _aged(incoming / "up-notes.txt", DAY * 3)
    return incoming


def test_the_receivers_entries_older_than_a_day_go_and_nothing_else(tmp_path):
    """The receiver's own entries (``up-<id>``, ``up-<id>.part``, a case file's
    ``up-<id>/`` with what it holds) a day and more old are removed; a younger one, a job's
    staging and any other name stay."""
    incoming = _folder(tmp_path / "sources")

    removed = retired_uploads.sweep_folder(tmp_path / "sources")

    assert sorted(removed) == sorted([UP, f"{UP2}.part", UP3])
    assert sorted(p.name for p in incoming.iterdir()) == sorted(
        ["up-" + "ab" * 16, "sources-20261129-074500-abcdef", "up-notes.txt"])
    assert (incoming / "sources-20261129-074500-abcdef" / "mondo.obo").read_bytes() == b"the job's own"


def test_a_link_is_removed_never_followed(tmp_path):
    """An entry that is a link goes as a name: its target, outside, stays. An
    ``.incoming`` that is itself a link is not a directory of its own and is not swept."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("not the receiver's")
    incoming = tmp_path / "registry" / ".incoming"
    incoming.mkdir(parents=True)
    (incoming / UP).symlink_to(outside)
    _aged(incoming / UP, DAY + 60)

    assert retired_uploads.sweep_folder(tmp_path / "registry") == [UP]
    assert (outside / "keep.txt").exists() and not (incoming / UP).is_symlink()

    linked = tmp_path / "linked"
    linked.mkdir()
    real = tmp_path / "real-incoming"
    real.mkdir()
    (real / UP2).write_bytes(b"x")
    _aged(real / UP2, DAY + 60)
    (linked / ".incoming").symlink_to(real)
    assert retired_uploads.sweep_folder(linked) == []
    assert (real / UP2).exists()


def test_the_start_sweeps_the_source_files_folder_and_the_registry_in_effect(tmp_path, monkeypatch):
    """`sweep` reads the two folders in effect and sweeps each; a folder not set is skipped,
    and the count is what went."""
    sources, registry = tmp_path / "sources", tmp_path / "registry"
    _folder(sources)
    _folder(registry)
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))

    assert retired_uploads.sweep() == 6
    assert retired_uploads.sweep() == 0

    monkeypatch.delenv("SHEPHERD_SOURCES_DIR")
    _aged(registry / ".incoming" / ("up-" + "ab" * 16), DAY + 60)
    assert retired_uploads.sweep() == 1


def test_the_lifespan_sweeps_after_the_saved_settings_apply_and_never_fails_the_start(
        tmp_path, monkeypatch):
    """The lifespan reads the folders in effect before the saved data locations are applied
    and runs the sweep once they are, over those and the folders in effect then; a read or a
    sweep that fails is logged, never raised."""
    import src.api.main as api

    source = inspect.getsource(api.lifespan)
    assert source.index("receiver_folders = _retired_upload_folders()") < source.index(
        "_apply_saved_settings()") < source.index("_sweep_retired_uploads(receiver_folders)") < (
        source.index("initialize_pipeline()"))

    def broken(environ=None, **_):
        raise OSError("disk gone")

    monkeypatch.setattr(retired_uploads, "sweep", broken)
    monkeypatch.setattr(retired_uploads, "folders", broken)
    assert api._retired_upload_folders() == []   # logged, not raised
    api._sweep_retired_uploads([tmp_path])   # logged, not raised


#: What a swept folder keeps of `_folder`'s: the younger entry, a job's staging, another name.
LEFT = sorted(["up-" + "ab" * 16, "sources-20261129-074500-abcdef", "up-notes.txt"])


def _start_with(tmp_path, monkeypatch, applied, saved):
    """The settings file holding `applied` and `saved` (a change saved but not applied
    where they differ), no data location set by the environment, and a runner of its
    own; the setting readers of the source files folder and the registry."""
    import src.api.services.data_locations as dl
    from src.api.services import training_manager as tm
    from src.config import server_settings
    from src.config.deployment_settings import ENV_SETTINGS_FILE, FORMAT

    settings = tmp_path / "settings" / "deployment.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"format": FORMAT, "applied": applied, "saved": saved}))
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(settings))
    for name in ("SHEPHERD_REGISTRY", "SHEPHERD_SOURCES_DIR", "SHEPHERD_WORKSPACES_ROOT",
                 "SHEPHERD_KG_PATH", "SHEPHERD_CHECKPOINT_PATH"):
        monkeypatch.delenv(name, raising=False)
    manager = tm.TrainingManager()
    monkeypatch.setattr(tm, "training_manager", manager)
    monkeypatch.setattr(dl, "training_manager", manager)
    monkeypatch.setattr(tm, "job_records_directory", lambda *_, **__: None)
    return {"registry": server_settings.cohort_registry,
            "sources_dir": server_settings.sources_directory}


@pytest.mark.parametrize("key", ["registry", "sources_dir"])
def test_a_pending_change_the_start_applies_leaves_no_leftover_in_the_folder_it_left(
        tmp_path, monkeypatch, key):
    """The receiver staged each file in the folder in effect when it was sent. A change of the
    results registry or the source files folder saved but not applied is applied at the next
    start (the upgrade's own among them), so the start's sweep covers the folder it moves away
    from as well as the one it moves to (the lane's review SRV-1, 2026-12-02: the sweep read
    the folders after the apply only, and the old folder's leftovers, a case file among them,
    stayed for good). Each keeps a younger entry, a job's staging and any other name."""
    from fastapi.testclient import TestClient

    import src.api.main as api

    old, new = tmp_path / "old", tmp_path / "new"
    _folder(old)
    _folder(new)
    in_effect = _start_with(tmp_path, monkeypatch, {key: str(old)}, {key: str(new)})[key]
    assert in_effect().value == old.resolve()

    with TestClient(api.app):
        assert in_effect().value == new.resolve()   # applied at the start
    for folder in (old, new):
        assert sorted(p.name for p in (folder / ".incoming").iterdir()) == LEFT, folder


@pytest.mark.parametrize("pending", [("registry",), ("sources_dir",), ("registry", "sources_dir")],
                         ids=["registry", "sources_dir", "both"])
def test_with_both_folders_set_a_pending_change_sweeps_every_old_and_new_folder_once(
        tmp_path, monkeypatch, pending):
    """**Both folders set, as a deployment sets them** (the lane's recheck NEW-1, 2026-12-02):
    the source files folder and the registry applied, and a change of one or both saved but
    not applied. The start applies it, and its sweep covers every folder in effect before and
    after: both old ones and each new one, each exactly once, though the folder not changed is
    in effect both before and after. The test above sets one folder only, so a merge that
    stopped at the first folder met twice, or kept only the first folder read before the
    apply, passed it."""
    from collections import Counter

    from fastapi.testclient import TestClient

    import src.api.main as api

    old = {key: tmp_path / f"{key}-old" for key in ("sources_dir", "registry")}
    new = {key: tmp_path / f"{key}-new" for key in pending}
    for folder in (*old.values(), *new.values()):
        _folder(folder)
    readers = _start_with(tmp_path, monkeypatch, {key: str(path) for key, path in old.items()},
                          {key: str(new.get(key, path)) for key, path in old.items()})
    swept = []
    sweep_folder = retired_uploads.sweep_folder

    def counted(root, **kwargs):
        swept.append(Path(root).resolve())
        return sweep_folder(root, **kwargs)

    monkeypatch.setattr(retired_uploads, "sweep_folder", counted)

    with TestClient(api.app):
        for key, reader in readers.items():
            assert reader().value == new.get(key, old[key]).resolve(), key   # applied
    every = [path.resolve() for path in (*old.values(), *new.values())]
    assert Counter(swept) == Counter(every), swept
    for folder in every:
        assert sorted(p.name for p in (folder / ".incoming").iterdir()) == LEFT, folder


@pytest.mark.parametrize("name", [UP, f"{UP}.part", "up-" + "A" * 32, "up-0123", "UP-" + "0" * 32,
                                  f"{UP}.json", "sources-20261129-074500-abcdef"])
def test_only_the_receivers_own_names_are_its(name):
    """The receiver named its entries ``up-`` and 32 lower-case hex digits, with ``.part``
    while one was received; no other name is read as its."""
    assert bool(retired_uploads._ENTRY.fullmatch(name)) == (name in (UP, f"{UP}.part"))
