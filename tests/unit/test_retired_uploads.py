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
link are left; the lifespan runs it after the saved settings are applied, and
a start never fails on it.

Module: tests/unit/test_retired_uploads.py
"""
from __future__ import annotations

import inspect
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
    """The lifespan runs the sweep once the saved data locations are applied (the folders in
    effect then), and a sweep that fails is logged, never raised."""
    import src.api.main as api

    source = inspect.getsource(api.lifespan)
    assert source.index("_apply_saved_settings()") < source.index("_sweep_retired_uploads()") < (
        source.index("initialize_pipeline()"))

    def broken(environ=None):
        raise OSError("disk gone")

    monkeypatch.setattr(retired_uploads, "sweep", broken)
    api._sweep_retired_uploads()   # logged, not raised


@pytest.mark.parametrize("name", [UP, f"{UP}.part", "up-" + "A" * 32, "up-0123", "UP-" + "0" * 32,
                                  f"{UP}.json", "sources-20261129-074500-abcdef"])
def test_only_the_receivers_own_names_are_its(name):
    """The receiver named its entries ``up-`` and 32 lower-case hex digits, with ``.part``
    while one was received; no other name is read as its."""
    assert bool(retired_uploads._ENTRY.fullmatch(name)) == (name in (UP, f"{UP}.part"))
