"""A package export: what goes in, what is refused, and how it is committed (CPU).

`docs/working/packages/SPEC.md` §B and §G.1 (the package round, 2026-12-01).
Server A is the production path's own (`tests/fixtures/package_world.py`): the
synthetic sources got into a store by the real acquisition, a workspace built
from them by `build_workspace`, a base and a disease child trained on it, and
the gene fixture derived. Every export here is the real
`package_transfer.export_package`, or the real `scripts/export_package.py` run
as a child; what a test injects (a failing drive, a file replaced between its
read and its copy) is put at the one call it stands for.

**Lane Q3 (SPEC I.2, I.7.2, I.8, 2026-12-02).** A also keeps a results
registry, the disease child measured on a data version by the real
measurement and registered (`build_world(measured=True)`). The ancestors left
out travel as lineage only, which must meet the carried run by its bytes and
fit one argument (`lineage_argument`); with Models' box ticked the carried
checkpoints' kept test results go, exactly I.1.3's files, checked with this
workspace's binding; unticked, the registry is never opened; the record is
read back from the drive; and `package_results` is imported only where a box
is ticked (the import-site test, I.7.2 item 4).

Module: tests/unit/test_package_export.py
"""
from __future__ import annotations

import ast
import errno
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

from tests.fixtures.package_world import (  # noqa: E402
    LABEL,
    LAYOUT,
    build_world,
    copy_world,
    export,
    export_request,
    kept_reports,
    lineage_of,
    run_dir,
    sha,
    tree,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "export_package.py"

#: What a model package of the disease child with its sources holds, besides
#: the runs' log names (which carry the time they were written).
WORKSPACE_FILES = {
    "workspace/edge_indices.pt", "workspace/kg.json", "workspace/kg.provenance.json",
    "workspace/node_features.pt", "workspace/num_nodes.json", "workspace/split_manifest.json",
    "workspace/train_samples.json", "workspace/val_samples.json",
    "workspace/workspace_build.json", "workspace/derived/gene_fixture/task_fixture.json",
    "workspace/derived/gene_fixture/train_samples.json",
    "workspace/derived/gene_fixture/val_samples.json",
}
SOURCE_FILES = {"sources/hp.obo", "sources/mondo.obo", "sources/phenotype.hpoa",
                "sources/genes_to_phenotype.txt"}
#: Files a run holds that never travel (§A.7), planted where they would be.
PLANTED = ("runtime.json", "graph_view.json", "final_metrics.json", "config.yaml",
           "graph_split.pt", "checkpoints/evaluations.json", "checkpoints/evaluations.json.lock",
           "reports/report.json", "notes.txt")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("server-a"), measured=True)


@pytest.fixture
def mine(world, tmp_path):
    """A copy of server A for one test, and an empty drive."""
    copy = copy_world(world, tmp_path / "a")
    drive = tmp_path / "drive"
    drive.mkdir()
    return copy, drive


def _export(request, progress=None):
    from src.evaluation.package_transfer import export_package

    return export_package(request, progress=progress)


def _refused(request, reason, *words, progress=None):
    from src.evaluation.package_transfer import TransferRefused

    with pytest.raises(TransferRefused) as caught:
        _export(request, progress)
    assert caught.value.reason == reason, caught.value.words
    for part in words:
        assert part in caught.value.words
    drive = Path(request.transfer_dir)
    assert not any(drive.iterdir()), f"left on the drive: {sorted(os.listdir(drive))}"
    return caught.value


def _members(package: Path):
    return set(tree(package)) - {"shepherd-package.json"}


# ---------------------------------------------------------------------------
# What goes in
# ---------------------------------------------------------------------------
def test_a_model_package_holds_its_allow_list_and_never_opens_anything_else(mine):
    from src.kg.package_format import read_manifest
    from tests.fixtures.opens import count_opens

    world, drive = mine
    planted = []
    for task in ("base", "disease"):
        for name in PLANTED:
            path = run_dir(world, task) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text("{}")
            planted.append(path)
    legacy = world.workspace / "checkpoints" / "best.pt"
    legacy.parent.mkdir()
    legacy.write_bytes(b"legacy")
    (world.workspace / "notes.txt").write_text("not a workspace file")
    (world.workspace / ".hidden").write_text("dot entry")
    planted += [legacy, world.workspace / "notes.txt", world.workspace / ".hidden"]
    with count_opens() as opens:
        result = _export(export_request(world, drive))
    package = result.path
    runs = {f"runs/{LAYOUT}/{world.runs[task]}" for task in ("base", "disease")}
    held = _members(package)
    assert WORKSPACE_FILES | SOURCE_FILES <= held
    others = held - WORKSPACE_FILES - SOURCE_FILES
    assert {path.rsplit("/", 2)[0] for path in others} == runs
    assert {path.split("/")[-2] for path in others} == {"checkpoints", "logs"}
    assert not any(path.endswith(("evaluations.json", ".lock")) for path in others)
    for path in planted:
        assert opens.opens(path) == 0, path
    # Every member is the bytes of its source, and its record lists them.
    manifest = read_manifest(package)
    assert {member.path for member in manifest.members} == held
    for member in manifest.members:
        source = (world.sources / {"genes_to_phenotype.txt": "genes_to_phenotype",
                                   "hp.obo": "hpo", "mondo.obo": "mondo",
                                   "phenotype.hpoa": "phenotype_hpoa"}[member.path[8:]]
                  / member.sha256 / member.path[8:]
                  if member.path.startswith("sources/") else
                  world.workspace / member.path[len("workspace/"):]
                  if member.path.startswith("workspace/") else world.workspace / member.path)
        assert sha(source) == member.sha256 == sha(package / member.path), member.path
    assert manifest.fingerprint == world.fingerprint and manifest.contents == "model"
    assert [run.role for run in manifest.runs] == ["ancestor", "model"]
    assert not (drive / ".incoming").exists()
    assert result.size_bytes == sum(m.size for m in manifest.members) + \
        (package / "shepherd-package.json").stat().st_size


def test_d7_every_file_opened_lies_in_the_allow_lists_sources(mine):
    """What the export opens on this server is the workspace's bound files,
    its build record and fixture, the runs' checkpoints and two kinds of log,
    and the store's kept files and receipts: nothing else in the workspace,
    no evaluation file."""
    from tests.fixtures.opens import count_opens

    world, drive = mine
    with count_opens() as opens:
        package = _export(export_request(world, drive)).path
    ws = world.workspace.resolve()
    store = world.sources.resolve()
    allowed = {ws / name[len("workspace/"):] for name in WORKSPACE_FILES}
    for task in ("base", "disease"):
        for path in (run_dir(world, task) / "checkpoints").glob("*.pt"):
            allowed.add(path.resolve())
        for path in (run_dir(world, task) / "logs").iterdir():
            allowed.add(path.resolve())
    seen = [Path(key) for key in opens.counts]
    inside = [path for path in seen if path.is_relative_to(ws)]
    assert inside and set(inside) <= allowed, sorted(set(inside) - allowed)
    assert {path for path in seen if path.is_relative_to(store)}, "the store was read"
    assert package.is_dir()


def test_a_workspace_package_holds_the_workspace_alone(mine):
    from src.kg.package_format import read_manifest

    world, drive = mine
    package = _export(export_request(world, drive, task=None, sources=False)).path
    assert _members(package) == WORKSPACE_FILES
    manifest = read_manifest(package)
    assert manifest.contents == "workspace" and manifest.runs == () and manifest.model is None
    assert manifest.gene_fixture is True and manifest.built_at is not None


# ---------------------------------------------------------------------------
# Refused, nothing left on the drive
# ---------------------------------------------------------------------------
def test_a_workspace_that_fails_its_own_checks_is_refused(mine):
    world, drive = mine
    kg = world.workspace / "kg.json"
    data = bytearray(kg.read_bytes())
    data[-3] ^= 1
    kg.write_bytes(bytes(data))
    _refused(export_request(world, drive), "not_exportable",
             "this workspace does not pass its own checks")


def test_a_file_whose_record_is_not_a_model_is_refused(mine):
    from tests.fixtures.registered_cohort import write_checkpoint_without_model_spec

    world, drive = mine
    target = run_dir(world, "disease") / "checkpoints" / "model-07-0.9000.pt"
    write_checkpoint_without_model_spec(target, data_dir=world.workspace)
    error = _refused(export_request(world, drive), "not_exportable",
                     "model-07-0.9000.pt, whose record this version cannot read")
    assert error.stage == "checking"


#: A loader's text holding what no reader may see: a device, a host and port, markup, a path.
LEAKY = ("cannot use device cuda:0 at 10.0.0.7:8264 <img src=x onerror=alert(1)> "
         "/srv/models/gb10/best.pt")
LEAKS = ("cuda:0", "10.0.0.7", "10.0.0.8", "8264", "onerror", "<img", "/srv/models", "gb10")


@pytest.mark.parametrize("raised", ["two lines", "one line"])
def test_a_checkpoint_the_loader_refuses_is_refused_by_its_kind_only(mine, monkeypatch, caplog,
                                                                     raised):
    """**A refused checkpoint read names its exception's kind only** (the owner's supplement,
    LR-S 三, 2026-12-07; the integration recheck's R-INT1-1): the loader's text, on two lines
    or one, holding a device, a host and port, markup and a path, never reaches the refusal's
    words, which the Datasets and Models package page draws as its "Not exported: " lead and
    Why row; they say the run, the file and ``Ref: <its kind>`` (`checkpoint_paths.refusal_line`)
    and the service log holds the whole text. Fails on 7c732fe, whose words carried the
    loader's text (`package_transfer._read_model`)."""
    import logging
    import pickle

    import src.evaluation.package_transfer as pt

    error = (RuntimeError(f"{LEAKY}\nretry via 10.0.0.8:8265") if raised == "two lines"
             else pickle.UnpicklingError(LEAKY))

    def unreadable(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(pt, "read_checkpoint", unreadable)
    world, drive = mine
    with caplog.at_level(logging.WARNING):
        refused = _refused(export_request(world, drive), "not_exportable",
                           f": the file cannot be read as a checkpoint; Ref: "
                           f"{type(error).__name__}.")
    assert refused.words.startswith("the run ") and refused.stage == "checking", refused.words
    for leak in LEAKS:
        assert leak not in refused.words, (leak, refused.words)
    assert str(error) in caplog.text


def test_a_workspace_check_that_fails_unexpectedly_says_its_kind_only(mine, monkeypatch, caplog):
    """The other broad handler of a workspace's checks (`package_transfer._checks_said`, R-INT1-1):
    a reader's refusal (a ``ValueError``) keeps its words (the test above it), and anything else
    is unexpected, said by its kind, its text in the service log."""
    import logging

    import src.evaluation.package_transfer as pt

    error = RuntimeError(LEAKY)

    def failing(_ws):
        raise error

    monkeypatch.setattr(pt, "verify_workspace", failing)
    world, drive = mine
    with caplog.at_level(logging.WARNING):
        refused = _refused(export_request(world, drive), "not_exportable",
                           "this workspace does not pass its own checks; Ref: RuntimeError")
    for leak in LEAKS:
        assert leak not in refused.words, (leak, refused.words)
    assert LEAKY in caplog.text


def _rewritten(path: Path, change) -> None:
    """The checkpoint at `path`, its payload changed by `change` (a test's
    own torch.save: what a training of another workspace would have written)."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    change(payload)
    torch.save(payload, path)


@pytest.mark.parametrize("role", ["split_manifest", "kg", "task_fixture"])
def test_a_checkpoint_recording_another_input_is_refused_by_name(mine, role):
    world, drive = mine
    target = run_dir(world, "disease") / "checkpoints" / "model-07-0.9000.pt"
    source = run_dir(world, "disease") / "checkpoints" / "last.pt"

    def change(payload):
        payload["training_input_digests"][role] = "0" * 64

    target.write_bytes(source.read_bytes())
    _rewritten(target, change)
    error = _refused(export_request(world, drive), "not_exportable", "model-07-0.9000.pt",
                     role)
    # The record's own reader refuses a role it names two ways (``kg``); the
    # comparison with this workspace refuses the others.
    assert ("does not match this workspace" in error.words
            or "whose record this version cannot read" in error.words)


def test_a_run_named_with_a_character_a_drive_refuses_is_refused_by_name(mine):
    world, drive = mine
    request = export_request(world, drive)
    os.rename(run_dir(world, "disease"), world.workspace / "runs" / LAYOUT / "a:b")
    request = replace(request, runs=(request.runs[0], (LAYOUT, "a:b")),
                      model=(LAYOUT, "a:b", "last.pt", request.model[3]))
    _refused(request, "not_exportable", "the run a:b has a name a drive cannot hold")


def test_a_kept_source_damaged_in_place_is_refused(mine):
    """DS-R3: the store's file changed without a change of size."""
    world, drive = mine
    kept = world.sources / "mondo" / world.digests["mondo"] / "mondo.obo"
    data = bytearray(kept.read_bytes())
    data[-2] ^= 1
    os.chmod(kept, 0o644)
    kept.write_bytes(bytes(data))
    _refused(export_request(world, drive), "kept_source",
             "the kept MONDO file does not match its digest.")


def test_a_source_the_workspace_was_not_built_from_is_refused(mine):
    world, drive = mine
    request = export_request(world, drive)
    request = replace(request, sources={**request.sources, "hpo": "1" * 64})
    _refused(request, "not_exportable", "the HPO file named is not the one this workspace")


def test_a_checkpoint_replaced_between_its_read_and_its_copy_is_refused(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.copy_member
    last = run_dir(world, "disease") / "checkpoints" / "last.pt"

    def replaced_first(source, target, **kwargs):
        if Path(source) == last:
            # What an epoch's save does to it, at the same size: only the
            # digest its one read took tells the two apart.
            data = bytearray(last.read_bytes())
            data[len(data) // 2] ^= 1
            last.write_bytes(bytes(data))
        return real(source, target, **kwargs)

    monkeypatch.setattr(pt, "copy_member", replaced_first)
    _refused(export_request(world, drive), "changed",
             f"the run {world.runs['disease']} changed while it was copied.")


def test_a_log_changed_during_its_copy_is_refused(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.copy_member

    def appended_after(source, target, **kwargs):
        digest = real(source, target, **kwargs)
        if Path(source).name == "progress.json":
            os.utime(source, ns=(1, 1))  # a write of the same size, seen by its stat
        return digest

    monkeypatch.setattr(pt, "copy_member", appended_after)
    _refused(export_request(world, drive), "changed", "changed while it was copied.")


@pytest.mark.parametrize("name", ["con", "Demo", "a:b", "demo."])
def test_a_package_name_a_drive_cannot_keep_is_refused(mine, name):
    world, drive = mine
    _refused(export_request(world, drive, name=name), "usage", "the package name is refused")


# ---------------------------------------------------------------------------
# The drive
# ---------------------------------------------------------------------------
def test_a_drive_that_does_not_keep_a_file_is_caught_by_the_read_back(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.file_sha256

    def bad_stick(path):
        found = real(path)
        return "0" * 64 if Path(path).name == "kg.json" else found

    monkeypatch.setattr(pt, "file_sha256", bad_stick)
    error = _refused(export_request(world, drive), "read_back",
                     "the drive did not keep kg.json as written.")
    assert error.stage == "verifying"


@pytest.mark.parametrize("code, reason, words", [
    (errno.ENOSPC, "no_space", "the drive is full: "),
    (errno.EFBIG, "too_large", "is larger than this drive holds in one file."),
    (errno.EROFS, "not_writable", "the service cannot write to the transfer folder."),
    (errno.EIO, "drive_gone", "the drive was removed or replaced while it was written."),
])
def test_a_drive_failing_during_the_copy_is_said_in_words(mine, monkeypatch, code, reason,
                                                         words):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.copy_member
    calls = []

    def failing(source, target, **kwargs):
        calls.append(source)
        if len(calls) == 3:
            raise OSError(code, os.strerror(code))
        return real(source, target, **kwargs)

    monkeypatch.setattr(pt, "copy_member", failing)
    error = _refused(export_request(world, drive), reason, words)
    if code == errno.ENOSPC:
        assert " of " in error.words and "were written." in error.words


def test_a_drive_replaced_before_or_while_it_is_written_stops_the_export(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    request = export_request(world, drive)
    _refused(replace(request, device=request.device + 1), "drive_gone",
             "the drive was removed or replaced.")
    real, seen = pt._same_device, []

    def swapped(folder, device):
        seen.append(folder)
        return len(seen) < 6 and real(folder, device)

    monkeypatch.setattr(pt, "_same_device", swapped)
    _refused(request, "drive_gone", "while it was written.")


def test_a_drive_without_room_for_the_package_and_its_margin_is_refused_first(mine,
                                                                              monkeypatch):
    import shutil

    import src.evaluation.package_transfer as pt

    world, drive = mine
    full = shutil._ntuple_diskusage(total=10 ** 12, used=10 ** 12 - 512 * 10 ** 6,
                                    free=512 * 10 ** 6)
    monkeypatch.setattr(pt.shutil, "disk_usage", lambda path: full)
    monkeypatch.setattr(pt, "DRIVE_MARGIN", 600 * 10 ** 6)
    monkeypatch.setattr(pt, "MIN_FREE_BYTES", 600 * 10 ** 6)
    _refused(export_request(world, drive), "no_space", "the drive has 512 MB free, and the "
             "package needs ")


# ---------------------------------------------------------------------------
# The commit
# ---------------------------------------------------------------------------
def test_the_record_is_written_last_and_nothing_is_under_the_name_before_the_rename(
        mine, monkeypatch):
    import src.evaluation.package_transfer as pt
    import src.kg.package_format as pf
    import src.utils.file_modes as fm

    world, drive = mine
    written = []
    real_chunks = fm.publish_chunks

    def chunks(target, pieces, **kwargs):
        written.append(Path(target).name)
        return real_chunks(target, pieces, **kwargs)

    monkeypatch.setattr(fm, "publish_chunks", chunks)
    monkeypatch.setattr(pf, "publish_chunks", chunks)
    final = drive / "fixture-20261201"
    real_rename = pt.publish_directory

    def rename(staged, target):
        assert not os.path.lexists(target)
        assert (Path(staged) / "shepherd-package.json").is_file()
        return real_rename(staged, target)

    monkeypatch.setattr(pt, "publish_directory", rename)
    _export(export_request(world, drive))
    assert written[-1] == "shepherd-package.json" and written.count("shepherd-package.json") == 1
    assert final.is_dir()


def test_every_file_and_folder_is_synced_and_dropped_from_the_cache_before_its_read_back(
        mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    events = []
    real_fsync, real_advise, real_sha = os.fsync, os.posix_fadvise, pt.file_sha256

    def fsync(fd):
        events.append(("fsync", os.fstat(fd).st_ino, os.readlink(f"/proc/self/fd/{fd}")))
        return real_fsync(fd)

    def advise(fd, offset, length, advice):
        events.append(("advise", os.fstat(fd).st_ino, advice))
        return real_advise(fd, offset, length, advice)

    def read_back(path):
        events.append(("read", os.stat(path).st_ino))
        return real_sha(path)

    real_scan = pt.scan_package

    def scan(directory):
        events.append(("scan", os.stat(Path(directory) / "shepherd-package.json").st_ino))
        return real_scan(directory)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "posix_fadvise", advise)
    monkeypatch.setattr(pt, "file_sha256", read_back)
    monkeypatch.setattr(pt, "scan_package", scan)
    package = _export(export_request(world, drive)).path
    record = (package / "shepherd-package.json").stat().st_ino
    # The record's own read-back (I.2.4): synced and dropped from the cache
    # before the scan reads it from the drive.
    scanned = next(i for i, e in enumerate(events) if e == ("scan", record))
    assert any(e[0] == "advise" and e[1] == record and e[2] == os.POSIX_FADV_DONTNEED
               for e in events[:scanned]), "the record was not dropped before its scan"
    assert any(e[0] == "fsync" and e[1] == record for e in events[:scanned])
    synced_files = {event[1] for event in events if event[0] == "fsync"}
    synced_paths = {event[2] for event in events if event[0] == "fsync"}
    members = sorted(_members(package))
    for name in [*members, "shepherd-package.json"]:
        assert (package / name).stat().st_ino in synced_files, name
    staging = str(drive.resolve() / ".incoming" / "package_export-20261201-000000-e0e0e0")
    folders = {f"{staging}/{m}".rsplit("/", 1)[0] for m in members} | {staging}
    assert folders <= synced_paths, sorted(folders - synced_paths)
    first_read = next(i for i, e in enumerate(events) if e[0] == "read")
    early = {e[2] for e in events[:first_read] if e[0] == "fsync"}
    assert folders <= early, f"synced only after the read-back began: {sorted(folders - early)}"
    assert str(drive.resolve()) in synced_paths  # the rename's parent
    for name in members:
        inode = (package / name).stat().st_ino
        advised = next(i for i, e in enumerate(events)
                       if e[0] == "advise" and e[1] == inode and e[2] == os.POSIX_FADV_DONTNEED)
        read = next(i for i, e in enumerate(events) if e[0] == "read" and e[1] == inode)
        assert advised < read, name


def test_a_name_that_appears_at_the_rename_is_never_replaced(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.publish_directory
    squatter = drive / "fixture-20261201"

    def appeared(staged, target):
        squatter.mkdir()
        (squatter / "theirs.txt").write_text("not ours")
        return real(staged, target)

    monkeypatch.setattr(pt, "publish_directory", appeared)
    from src.evaluation.package_transfer import TransferRefused

    with pytest.raises(TransferRefused) as caught:
        _export(export_request(world, drive))
    assert caught.value.reason == "name_taken"
    assert caught.value.words == ("a package named fixture-20261201 appeared in the folder. "
                                  "Nothing was replaced.")
    assert sorted(os.listdir(drive)) == ["fixture-20261201"]
    assert tree(squatter) == {"theirs.txt": sha(b"not ours")}


def test_an_existing_package_of_the_name_is_refused_before_anything_is_read(mine):
    world, drive = mine
    (drive / "fixture-20261201").mkdir()
    from src.evaluation.package_transfer import TransferRefused, export_package

    with pytest.raises(TransferRefused) as caught:
        export_package(export_request(world, drive), progress=None)
    assert caught.value.reason == "name_taken" and caught.value.stage == "checking"


def test_a_run_trained_on_the_fixture_is_refused_when_the_fixture_does_not_go(mine):
    """The fixture travels only when its reader passes (A.7); a run that
    records it is then refused by name, never sent without it."""
    world, drive = mine
    record = world.workspace / "derived" / "gene_fixture" / "task_fixture.json"
    target = run_dir(world, "disease") / "checkpoints" / "model-07-0.9000.pt"
    target.write_bytes((run_dir(world, "disease") / "checkpoints" / "last.pt").read_bytes())

    def change(payload):
        payload["training_input_digests"]["task_fixture"] = sha(record)

    _rewritten(target, change)
    record.write_text("{}")
    _refused(export_request(world, drive), "not_exportable", "model-07-0.9000.pt",
             "task_fixture")


def test_a_run_continued_from_a_file_its_parent_run_does_not_hold_is_refused(mine):
    """P3-R2 (C.3 step 4.4, B.2 step 1): a child whose record names a parent
    file the carried parent run does not hold never travels; each reader
    passes the file, and the run's agreement with itself refuses it."""
    world, drive = mine
    last = run_dir(world, "disease") / "checkpoints" / "last.pt"

    def change(payload):
        payload["parent"]["sha256"] = "ab" * 32

    _rewritten(last, change)
    error = _refused(export_request(world, drive), "not_exportable",
                     f"the run {world.runs['disease']} does not agree with itself",
                     f"last.pt was continued from a file its parent run {world.runs['base']} "
                     "does not hold")
    assert error.stage == "checking"


# ---------------------------------------------------------------------------
# The command, as the runner starts it
# ---------------------------------------------------------------------------
#: The export command, held where a test asks: the same script, run as
#: itself (`runpy`), with one call wrapped to write READY and wait for GO.
DRIVER = textwrap.dedent('''
    import os, runpy, signal, sys, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    import src.evaluation.package_transfer as pt
    ready, go, where = (Path(os.environ["PKG_READY"]), Path(os.environ["PKG_GO"]),
                        os.environ["PKG_HOLD"])
    def hold():
        ready.write_text("held")
        while not go.exists():
            time.sleep(0.05)
    if where == "copy":
        real = pt.copy_member
        def held(*args, **kwargs):
            if not ready.exists():
                hold()
            return real(*args, **kwargs)
        pt.copy_member = held
    elif where == "rename":
        real = pt.publish_directory
        def held(staged, target):
            os.kill(os.getpid(), signal.SIGINT)  # a cancel landing at the commit
            time.sleep(0.2)
            return real(staged, target)
        pt.publish_directory = held
    elif where == "unreadable":
        import pickle
        def unreadable(*_args, **_kwargs):
            raise pickle.UnpicklingError(os.environ["PKG_RAISE"])
        pt.read_checkpoint = unreadable
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def _argv(request, progress: Path):
    args = ["--transfer-dir", str(request.transfer_dir), "--device", str(request.device),
            "--name", request.name, "--contents", request.contents,
            "--workspace-dir", str(request.workspace_dir),
            "--workspace-name", request.workspace_name, "--fingerprint", request.fingerprint,
            "--job-id", request.job_id, "--progress-file", str(progress)]
    for layout, run in request.runs:
        args += ["--run", f"{layout}/{run}"]
    if request.model is not None:
        args += ["--model", "/".join(request.model[:3]) + f"={request.model[3]}"]
    if request.sources:
        args += ["--sources-dir", str(request.sources_dir)]
        for role, digest in request.sources.items():
            args += ["--source", f"{role}={digest}"]
    if request.lineage:
        from src.evaluation.package_transfer import lineage_argument

        args += ["--lineage", lineage_argument(request.lineage)]
    if request.registry is not None:
        args += ["--results", "--registry", str(request.registry)]
    return args


def _env(**extra):
    env = {**os.environ, **extra}
    env.pop("SHEPHERD_JOB_OWNER_PID", None)
    return env


def test_the_command_publishes_and_says_so(mine, tmp_path):
    from src.utils.job_progress import PUBLISHED, read_progress

    world, drive = mine
    request = export_request(world, drive)
    progress = tmp_path / f"{request.job_id}.progress.json"
    done = subprocess.run([sys.executable, str(SCRIPT), *_argv(request, progress)],
                          capture_output=True, text=True, timeout=300, env=_env())
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Exported fixture-20261201 on this server's own disk" in done.stdout
    assert read_progress(progress)["stage"] == PUBLISHED
    assert sorted(os.listdir(drive)) == ["fixture-20261201"]


def test_the_command_refuses_in_words_and_with_usage_errors(mine, tmp_path):
    world, drive = mine
    request = export_request(world, drive)
    progress = tmp_path / "p.json"
    refused = subprocess.run([sys.executable, str(SCRIPT),
                              *_argv(replace(request, device=request.device + 1), progress)],
                             capture_output=True, text=True, timeout=300, env=_env())
    assert refused.returncode == 1
    assert refused.stderr.strip().splitlines()[-1] == \
        "Not exported: the drive was removed or replaced."
    usage = subprocess.run([sys.executable, str(SCRIPT),
                            *_argv(replace(request, name="Demo"), progress)],
                           capture_output=True, text=True, timeout=300, env=_env())
    assert usage.returncode == 2 and "cannot name a package" in usage.stderr
    assert not any(drive.iterdir())


def test_a_refusal_printed_after_a_logged_traceback_stays_in_the_jobs_tail(mine, tmp_path):
    """**A package job's refusal after a traceback it logged keeps its words in the job's tail**
    (the review of lane G, LR2G-TAIL-1; PLAN §6, R-INT1-2; LR-S 三: an expected refusal keeps its
    specific guidance). `package_transfer._read_model` logs a checkpoint torch cannot read with
    its traceback (``exc_info``), then the command refuses: "Not exported: …". The job runner reads
    the command's stdout and stderr as one stream through `training_manager.OutputTail`, which
    took the refusal for the next line of the exception's message and dropped it, so the job's
    tail and error message held the one unexpected-error line in its place. Here the real command
    (its loader stood in, raising a text on two lines with a device, an address, markup and a
    path), its output read as the runner reads it: the traceback one line naming its kind, the
    refusal after it whole, nothing of the loader's text. Fails on 80b0f7d."""
    from src.api.services import training_manager as tm

    world, drive = mine
    request = export_request(world, drive)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{request.job_id}.progress.json"
    done = subprocess.run([sys.executable, str(driver), *_argv(request, progress)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                          env=_env(PKG_READY=str(tmp_path / "ready"), PKG_GO=str(tmp_path / "go"),
                                   PKG_HOLD="unreadable",
                                   PKG_RAISE=f"{LEAKY}\nretry via 10.0.0.8:8265"))
    assert done.returncode == 1, done.stdout[-3000:]
    assert "could not be read" in done.stdout and LEAKY in done.stdout, done.stdout[-3000:]
    tail = tm.OutputTail(request.job_id)
    kept = [line for printed in done.stdout.splitlines() for line in tail.feed(printed)] + tail.close()
    assert kept[-1].startswith("Not exported: the run "), kept
    assert kept[-1].endswith(": the file cannot be read as a checkpoint; Ref: UnpicklingError."), kept
    assert kept[-2] == tm.unexpected_output_line(request.job_id, "UnpicklingError"), kept
    assert kept[-3].endswith("could not be read") and " - WARNING - Checkpoint " in kept[-3], kept
    shown = "\n".join(kept)
    assert [leak for leak in (*LEAKS, "Traceback", "retry via") if leak in shown] == [], kept
    assert not any(drive.iterdir())


def _held(tmp_path, request, where):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    ready, go = tmp_path / "ready", tmp_path / "go"
    progress = tmp_path / f"{request.job_id}.progress.json"
    child = subprocess.Popen([sys.executable, str(driver), *_argv(request, progress)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=_env(PKG_READY=str(ready), PKG_GO=str(go), PKG_HOLD=where))
    return child, ready, go, progress


def test_a_sigint_during_the_copy_is_exit_130_and_leaves_no_staging(mine, tmp_path):
    world, drive = mine
    child, ready, go, _progress = _held(tmp_path, export_request(world, drive), "copy")
    deadline = time.monotonic() + 120
    while not ready.exists():
        assert child.poll() is None, child.communicate()
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert (drive / ".incoming").is_dir()
    child.send_signal(signal.SIGINT)
    out, err = child.communicate(timeout=120)
    assert child.returncode == 130, err[-2000:]
    assert "Cancelled: no package was written" in err
    assert not any(drive.iterdir())


def test_a_sigint_at_the_rename_is_held_and_the_export_completes(mine, tmp_path):
    from src.utils.job_progress import PUBLISHED, read_progress

    world, drive = mine
    child, _ready, _go, progress = _held(tmp_path, export_request(world, drive), "rename")
    out, err = child.communicate(timeout=300)
    assert child.returncode == 0, err[-2000:]
    assert read_progress(progress)["stage"] == PUBLISHED
    assert sorted(os.listdir(drive)) == ["fixture-20261201"]


def test_the_record_reads_back_as_the_package_record_of_its_export(mine):
    world, drive = mine
    package = _export(export_request(world, drive)).path
    record = json.loads((package / "shepherd-package.json").read_text())
    assert record["format"] == "shepherd-package/1"
    assert record["exporter"]["job_id"] == "package_export-20261201-000000-e0e0e0"
    assert set(record["exporter"]) == {"revision", "dirty", "job_id"}
    assert all(not str(value).startswith("/") for value in record["workspace"].values())
    assert record["model"]["run"] == world.runs["disease"]


# ---------------------------------------------------------------------------
# The lineage (I.2.2, I.2.4)
# ---------------------------------------------------------------------------
def _child_alone(world, drive, **changes):
    """The disease child's export with its base left out: the base as the
    lineage the service would pass (`lineage_of` a whole package's record)."""
    from src.kg.package_format import read_manifest

    whole = export(world, drive, name="whole", job_id="package_export-20261201-000000-e9e9e9")
    lineage = lineage_of(read_manifest(whole))
    return export_request(world, drive, runs=((LAYOUT, world.runs["disease"]),),
                          lineage=lineage, **changes), whole


def test_ancestors_left_out_carry_only_the_model_s_run_with_its_lineage(mine):
    from src.kg.package_format import read_manifest

    world, drive = mine
    request, whole = _child_alone(world, drive)
    package = _export(request).path
    manifest = read_manifest(package)
    assert [(run.name, run.role) for run in manifest.runs] == [(world.runs["disease"], "model")]
    assert manifest.lineage == request.lineage
    assert [g.run for g in manifest.lineage] == [world.runs["base"]]
    assert not [path for path in _members(package) if world.runs["base"] in path]
    assert _members(package) < _members(whole)


@pytest.mark.parametrize("case", ["another digest", "with its ancestors carried",
                                  "a generation that is a carried run"])
def test_a_lineage_that_does_not_meet_the_runs_is_refused(mine, case):
    """I.2.4: the carried root's parent, as its checkpoints read here name it,
    must be the lineage's last generation and one of its digests; a lineage
    given with the base carried meets no run (it would join above the base);
    and no generation may be a run the package carries (I.1.5, check 2)."""
    world, drive = mine
    request, whole = _child_alone(world, drive)
    unmet = world.runs["disease"]
    if case == "another digest":
        top = request.lineage[-1]
        request = replace(request, lineage=(replace(top, checkpoints=tuple(
            (file, "0" * 63 + str(n)) for n, (file, _sha) in enumerate(top.checkpoints))),))
    elif case == "with its ancestors carried":
        base = replace(request.lineage[-1], run="20260901-000000_base_cccccc")
        request = replace(request, runs=export_request(world, drive).runs, lineage=(base,))
        unmet = world.runs["base"]
    else:
        # The child itself as a first generation, the base after it: a lineage
        # that reads by its own rules and meets the child, yet states a run
        # the package carries.
        base = request.lineage[-1]
        child = replace(base, run=world.runs["disease"], parent_run=None, parent_sha256=None,
                        checkpoints=((("last.pt", request.model[3])),), files=2)
        request = replace(request, lineage=(child, replace(
            base, parent_run=child.run, parent_sha256=request.model[3])))
    import shutil

    shutil.rmtree(whole)
    error = _refused(request, "usage", f"the lineage given does not meet the run {unmet}.")
    assert error.stage == "checking"


def _at_every_limit():
    """32 generations of 16 files, every text at its 200-character limit:
    about 193 kB once encoded (SPEC Deviations, lane Q1)."""
    from src.kg.package_format import LINEAGE_FILES_MAX, LINEAGE_MAX, Generation

    lineage = []
    for n in range(LINEAGE_MAX):
        run = f"{n:03d}" + "r" * 197
        files = tuple((f"{k:02d}" + "f" * 195 + ".pt", f"{n:02x}{k:02x}" * 16)
                      for k in range(LINEAGE_FILES_MAX))
        parent = (lineage[-1].run, lineage[-1].checkpoints[0][1]) if lineage else (None, None)
        lineage.append(Generation("gatv2", run, "t" * 200, "s" * 200, "o" * 200, "i" * 200,
                                  "f" * 64, *parent, 99, files))
    return tuple(lineage)


def test_a_lineage_longer_than_an_argument_is_refused_in_words_and_today_s_names_pass(mine):
    """Q1's open point (I.2.4): a lineage at every text limit passes Linux's
    128 kB limit for one argument, so it cannot be passed on the command line
    at all (the exec fails, E2BIG). It is refused before anything is read, in
    words, by the one rule the export and the service's start share
    (`lineage_argument`); a lineage of today's names, and an argument of the
    bound's length, pass."""
    from src.evaluation.package_transfer import (
        LINEAGE_ARGUMENT_MAX,
        TransferRefused,
        lineage_argument,
    )
    from src.kg.package_format import encode_lineage

    big = _at_every_limit()
    text = encode_lineage(big)
    assert len(text) > 128 * 1024 > LINEAGE_ARGUMENT_MAX
    with pytest.raises(OSError) as caught:
        subprocess.run([sys.executable, "-c", "pass", text], check=False)
    assert caught.value.errno == errno.E2BIG
    at_bound = subprocess.run([sys.executable, "-c", "import sys; print(len(sys.argv[1]))",
                               "x" * LINEAGE_ARGUMENT_MAX], capture_output=True, text=True)
    assert at_bound.stdout.strip() == str(LINEAGE_ARGUMENT_MAX)

    with pytest.raises(TransferRefused) as refused:
        lineage_argument(big)
    assert (refused.value.reason, refused.value.stage) == ("usage", "checking")
    assert refused.value.words.startswith("the record of the runs it was trained from takes ")
    assert "Include the runs it was trained from" in refused.value.words

    world, drive = mine
    request, whole = _child_alone(world, drive)
    assert len(lineage_argument(request.lineage)) <= LINEAGE_ARGUMENT_MAX
    import shutil

    shutil.rmtree(whole)
    big_request = replace(request, lineage=big)
    _refused(big_request, "usage", "the record of the runs it was trained from takes ")


# ---------------------------------------------------------------------------
# Test results (I.1.3, I.2.3, I.7.2 item 5)
# ---------------------------------------------------------------------------
def _registry_files(world):
    (run_id, run), = kept_reports(world).items()
    version = world.registry / "versions" / LABEL
    return run_id, run, version


def test_results_ticked_carry_exactly_the_carried_checkpoint_s_kept_results(mine):
    from src.kg.package_format import read_manifest

    world, drive = mine
    run_id, run, version = _registry_files(world)
    result = _export(export_request(world, drive, results=True))
    package = result.path
    results = {path for path in _members(package) if path.startswith("results/")}
    assert results == {f"results/{LABEL}/cohort.json", f"results/{LABEL}/samples.json",
                       f"results/{LABEL}/{run_id}/report.json",
                       f"results/{LABEL}/{run_id}/ranks.json"}
    for path in results:
        source = (version / path.split("/", 2)[2]) if path.count("/") == 2 \
            else run / path.rsplit("/", 1)[1]
        assert sha(package / path) == sha(source), path
    manifest = read_manifest(package)
    (version_entry,) = manifest.results.versions
    (report,) = manifest.results.reports
    assert (version_entry.label, version_entry.kind) == (LABEL, "supplied")
    assert (report.run_id, report.registered) == (run_id, True)
    assert report.checkpoint_sha256 == sha(run_dir(world, "disease") / "checkpoints" / "last.pt")
    assert result.results == manifest.results and result.staying == {"unchecked": 0,
                                                                     "not_kept": 0}


def test_results_unticked_never_open_the_registry(mine):
    from tests.fixtures.opens import count_opens

    world, drive = mine
    with count_opens() as opens:
        package = _export(export_request(world, drive)).path
    registry = str(world.registry.resolve())
    assert not [path for path in [*opens.counts, *opens.listings]
                if path == registry or path.startswith(registry + os.sep)]
    assert not [path for path in _members(package) if path.startswith("results/")]


def test_results_ticked_open_only_what_a_result_is_checked_by(mine):
    """I.7.2 item 5: the versions' ``cohort.json``, the runs named for a
    carried checkpoint, the files of the version they were measured on, and
    the ledger beside the carried checkpoint; never a usage history, notes, a
    mark, a lock, ``sources/`` or a run named for another checkpoint."""
    from tests.fixtures.opens import count_opens

    world, drive = mine
    run_id, run, version = _registry_files(world)
    other = version / "reports" / f"20261201T000000Z-{'ab' * 6}-00000000"
    other.mkdir()
    (other / "report.json").write_text("{}")
    (version / "reports" / "notes.jsonl").write_text("{}\n")
    (run / "imported.json").write_text("{}")
    never = [other / "report.json", version / "reports" / "notes.jsonl",
             run / "imported.json", *sorted((version / "reports").glob("usage.jsonl*")),
             *sorted((world.registry / "sources").iterdir())]
    with count_opens() as opens:
        _export(export_request(world, drive, results=True))
    for path in never:
        assert opens.opens(path) == 0, path
    assert opens.listings.get(os.path.realpath(other), 0) == 0
    allowed = {os.path.realpath(path) for path in (
        version / "cohort.json", version / "samples.json", run / "report.json",
        run / "ranks.json")}
    registry = str(world.registry.resolve())
    opened = {path for path in opens.counts if path.startswith(registry + os.sep)}
    assert opened and opened <= allowed, sorted(opened - allowed)
    ledger = run_dir(world, "disease") / "checkpoints" / "evaluations.json"
    assert opens.opens(ledger) >= 1


def test_results_are_checked_with_this_workspace_s_binding(mine, monkeypatch):
    """S8: the child checks each result with the workspace's own binding
    (I.2.3), so a result the target's binding check would refuse stays here,
    counted, and the package carries none."""
    import src.evaluation.package_results as pr
    from src.evaluation.cohort_registry import CohortBindingMismatch
    from src.evaluation.workspace_check import verify_workspace

    world, drive = mine
    bound, _cohorts, _digests, record = verify_workspace(world.workspace)
    seen = []

    def another_graph(manifest, graph, record_sha256):
        seen.append((dict(graph), record_sha256))
        raise CohortBindingMismatch("mapped against another graph", ["kg"])

    monkeypatch.setattr(pr, "verify_cohort_binding", another_graph)
    result = _export(export_request(world, drive, results=True))
    assert seen == [(dict(bound), record.identity.sha256)]
    assert result.results is None and result.staying == {"unchecked": 1, "not_kept": 0}
    assert not [path for path in _members(result.path) if path.startswith("results/")]
    assert json.loads((result.path / "shepherd-package.json").read_text())["results"] is None


def test_a_record_the_drive_does_not_keep_is_refused_at_its_read_back(mine, monkeypatch):
    """Decision row 6, I.2.4: the record is put on disk, dropped from the page
    cache and read back from the drive; a record that reads back as other
    bytes (still a valid record) is refused, and nothing is published."""
    import src.evaluation.package_transfer as pt

    world, drive = mine
    real = pt.publish_bytes

    def kept_otherwise(target, data, **kwargs):
        digest = real(target, data, **kwargs)
        if Path(target).name == "shepherd-package.json":
            Path(target).write_bytes(data + b" ")
        return digest

    monkeypatch.setattr(pt, "publish_bytes", kept_otherwise)
    error = _refused(export_request(world, drive), "read_back",
                     "the drive did not keep the package as written.")
    assert error.stage == "publishing"


def test_a_package_of_more_files_than_a_record_lists_is_refused(mine, monkeypatch):
    import src.evaluation.package_transfer as pt

    world, drive = mine
    monkeypatch.setattr(pt, "MAX_MEMBERS", 20)
    _refused(export_request(world, drive, results=True), "not_exportable",
             "the package would list more than 20 files.")


def test_the_command_carries_a_lineage_and_test_results_and_says_what_went(mine, tmp_path):
    from src.kg.package_format import read_manifest

    world, drive = mine
    request, whole = _child_alone(world, drive, results=True)
    import shutil

    shutil.rmtree(whole)
    done = subprocess.run([sys.executable, str(SCRIPT), *_argv(request, tmp_path / "p.json")],
                          capture_output=True, text=True, timeout=300, env=_env())
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Test results: 1 carried, measured on 1 data version." in done.stdout
    manifest = read_manifest(drive / request.name)
    assert manifest.lineage == request.lineage and manifest.results is not None


@pytest.mark.parametrize("extra, words", [
    (["--results"], "No results registry is set, and --registry is not given"),
    (["--registry", "/srv/registry"], "--results and --registry go together"),
    (["--results", "--registry", "relative"], "--registry relative is not an absolute path"),
    (["--lineage", "[{"], "--lineage is not a lineage: its record is not plain data"),
    (["--lineage", "{}"], "--lineage is not a lineage: its record does not follow its format"),
])
def test_the_command_refuses_a_lineage_or_results_it_cannot_act_on(mine, tmp_path, extra,
                                                                  words):
    world, drive = mine
    done = subprocess.run([sys.executable, str(SCRIPT),
                           *_argv(export_request(world, drive), tmp_path / "p.json"), *extra],
                          capture_output=True, text=True, timeout=300, env=_env())
    assert done.returncode == 2 and words in done.stderr, done.stderr[-2000:]
    assert not any(drive.iterdir())


# ---------------------------------------------------------------------------
# I.7.2 item 4: evaluation data's module, imported only where a box is ticked
# ---------------------------------------------------------------------------
#: The functions of each package module that may import `package_results`
#: (each called only when a box is ticked or a record holds results).
RESULTS_IMPORTERS = {
    "src/evaluation/package_transfer.py": {"_export_results", "_import_results"},
    "src/api/services/packages.py": {"_results_plan", "_results_preview"},
}


_PACKAGE_RESULTS = "src.evaluation.package_results"


def _results_imports(path: Path, package: str):
    """Each import of `src.evaluation.package_results` in `path`, a module of
    the package `package` (against which a relative import is resolved), by
    the function it sits in (None at module level)."""
    tree_ = ast.parse(path.read_text(encoding="utf-8"))
    found = []

    def imported(child) -> bool:
        if isinstance(child, ast.Import):
            return any(alias.name == _PACKAGE_RESULTS
                       or alias.name.startswith(f"{_PACKAGE_RESULTS}.") for alias in child.names)
        if not isinstance(child, ast.ImportFrom):
            return False
        base = child.module or ""
        if child.level:
            parts = package.split(".")
            parts = parts[:len(parts) - (child.level - 1)]
            base = ".".join([*parts, *([child.module] if child.module else [])])
        return base == _PACKAGE_RESULTS or base.startswith(f"{_PACKAGE_RESULTS}.") or any(
            f"{base}.{alias.name}" == _PACKAGE_RESULTS for alias in child.names)

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                else function
            if imported(child):
                found.append(function)
            visit(child, inner)

    visit(tree_, None)
    return found


def _package_of(name: str) -> str:
    return ".".join(Path(name).with_suffix("").parts[:-1])


def test_package_results_is_imported_only_where_a_box_is_ticked():
    for name, allowed in RESULTS_IMPORTERS.items():
        found = _results_imports(REPO / name, _package_of(name))
        assert set(found) <= allowed, (name, found)
    name = "src/evaluation/package_transfer.py"
    assert sorted(_results_imports(REPO / name, _package_of(name))) == [
        "_export_results", "_import_results"]


def test_the_import_site_check_sees_every_form_of_import(tmp_path):
    """Absolute and relative, at module level and in a function (review
    Q3-R7: ``from . import package_results`` was not seen); an import of a
    sibling module is not one."""
    planted = tmp_path / "planted.py"
    planted.write_text("from src.evaluation import package_results\n"
                       "def _export_results():\n"
                       "    import src.evaluation.package_results as pr\n"
                       "def _a():\n"
                       "    from . import package_results\n"
                       "def _b():\n"
                       "    from .package_results import stage\n"
                       "def _c():\n"
                       "    from ..evaluation import package_results\n"
                       "def _d():\n"
                       "    from . import package_format\n"
                       "    from .. import evaluation\n")
    assert _results_imports(planted, "src.evaluation") == [
        None, "_export_results", "_a", "_b", "_c"]


@pytest.mark.parametrize("changes, words", [
    ({"task": None, "lineage": "base"}, "a workspace package carries no lineage and no test"),
    ({"task": None, "results": True}, "a workspace package carries no lineage and no test"),
    ({"registry": Path("relative")}, "the results registry is named by its absolute path"),
])
def test_a_request_that_cannot_carry_a_lineage_or_results_is_refused_first(mine, changes,
                                                                           words):
    world, drive = mine
    changes = dict(changes)
    if changes.get("lineage") == "base":
        request, whole = _child_alone(world, drive)
        import shutil

        shutil.rmtree(whole)
        changes["lineage"] = request.lineage
    _refused(export_request(world, drive, **changes), "usage", words)


def test_a_test_result_changed_while_it_is_copied_is_refused(mine, monkeypatch):
    """I.2.5: a kept report replaced between its check and its copy (at its
    size, so only the digest its reader gave tells): refused by its run id."""
    import src.evaluation.package_transfer as pt

    world, drive = mine
    run_id, run, _version = _registry_files(world)
    real = pt.copy_member

    def replaced(source, target, **kwargs):
        if Path(source) == run / "ranks.json":
            data = bytearray(Path(source).read_bytes())
            data[len(data) // 2] ^= 1
            Path(source).write_bytes(bytes(data))
        return real(source, target, **kwargs)

    monkeypatch.setattr(pt, "copy_member", replaced)
    _refused(export_request(world, drive, results=True), "changed",
             f"the test results of {run_id} changed while they were copied.")


# ---------------------------------------------------------------------------
# N3 fix round 5 (BACKLOG 122): the export job's own reads of this server's files
# that the system refuses, each said by its class with the class's step
# ---------------------------------------------------------------------------
def _plain(html: str) -> str:
    import re
    from html import unescape

    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def _served(world, member: str):
    """This server's file behind the package path of `member` ("source": the kept HPO file,
    "workspace": the workspace's kg.json, "run": the disease child's ``last.pt``), and that
    package path."""
    if member == "source":
        return (world.sources / "hpo" / world.digests["hpo"] / "hp.obo", "sources/hp.obo")
    if member == "workspace":
        return world.workspace / "kg.json", "workspace/kg.json"
    return (run_dir(world, "disease") / "checkpoints" / "last.pt",
            f"runs/{LAYOUT}/{world.runs['disease']}/checkpoints/last.pt")


class _Recorded:
    """A job's progress that keeps the items said (`package_transfer.record_refusal`'s)."""

    def __init__(self):
        self.items = {}

    def item(self, key, level, **kwargs):
        self.items[key] = {"level": level, **kwargs}


def _ended_card(drive, sources, recorded, stage):
    from src.webui.components import package_panel as pp

    job = {"job_id": "package_export-20261220-074000-ab12cd", "kind": "package_export",
           "status": "failed", "started": "2026-12-20T07:40:00Z",
           "ended": "2026-12-20T07:45:00Z", "error_message": None,
           "inputs": {"transfer_dir": str(drive), "sources_dir": str(sources)},
           "progress": {"stage": stage, "items": recorded}, "after_publish": False}
    return _plain(pp.export_ended_html(pp._with_roots(job)))


@pytest.mark.parametrize("fault, errno_name", [
    *(("open", name) for name in ("EMFILE", "ENFILE", "EIO", "EACCES", "EPERM")),
    ("read", "EIO"), ("read", "EACCES")])
@pytest.mark.parametrize("member", ["source", "workspace", "run"])
def test_a_server_file_the_system_refuses_at_the_copy_is_said_by_its_class_at_that_stage(
        mine, monkeypatch, caplog, member, fault, errno_name):
    """**N3 fix round 5, P5-2** (BACKLOG 122; the probe of wt/n3's head b1b5ab66, 2026-12-20):
    the copy of a file kept on this server (a kept source, a workspace's file, a run's
    checkpoint) whose open or read the system refused (a file the service may stat but not
    read, a read EIO, no descriptor free) is not the drive's: `_copy_refusal` returned None
    for it, `_copy_all` raised the `OSError`, the command printed "Not exported: <strerror>."
    and the end card said "✕ Not exported: Permission denied." with nothing logged; a refused
    read, naming no file, was said as "the drive was removed or replaced". Now it is a refusal
    at the copy stage, "<package path> could not be read on this server (<class>).", its
    reason the class's code the store's readers use (`source_store.READ_REFUSED`), so the card
    says the class's step for the administrator and no other, logged once with the file and
    the exception; never the system's text. Once the fault is gone, the same export goes."""
    import logging

    import src.kg.package_format as pf
    from src.config import system_refusals
    from src.evaluation.package_transfer import record_refusal
    from src.kg.source_store import READ_REFUSED
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    served, path = _served(world, member)
    marker = f"N3R5_COPY_{member}_{fault}_{errno_name}"
    code, refused = getattr(errno, errno_name), CLASSES[errno_name]
    real = pf.open_regular

    class ReadRefused:
        def __init__(self, handle):
            self.handle = handle

        def read(self, *_args):
            raise OSError(code, marker)

        def fileno(self):
            return self.handle.fileno()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.handle.close()

    def opener(source, **kwargs):
        if Path(source) == served:
            if fault == "open":
                raise OSError(code, marker, str(source))
            return ReadRefused(real(source, **kwargs))
        return real(source, **kwargs)

    request = export_request(world, drive)
    caplog.clear()
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(pf, "open_regular", opener)
        error = _refused(request, READ_REFUSED[refused])
    said, step = system_refusals.words(refused, "read"), system_refusals.next_step(refused)
    assert (error.words, error.stage) == (f"{path} could not be read on this server ({said}).",
                                          "copying"), error.words
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1 and str(served) in logged[0].getMessage(), \
        [rec.getMessage() for rec in caplog.records]
    recorded = _Recorded()
    record_refusal(recorded, error)
    card = _ended_card(drive, world.sources, recorded.items, "copying")
    assert card.startswith(f"✕ Not exported: {path} could not be read on this server ({said}). "
                           f"No package was written. {step}"), card
    assert [text for text in (marker, "Errno", "OSError", "Error", *pp.EXPORT_NEXT.values())
            if text in card] == [], card
    assert _export(request).path.name == request.name


def test_a_run_folder_the_system_refuses_to_list_is_said_by_its_class(mine, monkeypatch,
                                                                     caplog):
    """**N3 fix round 5, the export's run listing** (BACKLOG 122; the cross-layer step's F2,
    `package_transfer._checked_run`): a run's ``checkpoints`` folder whose listing the
    system refused said "the run <run>'s checkpoints cannot be listed (<strerror>).", reason
    ``not_exportable``, so the card's step was "Rebuild the workspace, then export again.".
    Now its class, logged once, the class's step; the next export goes."""
    import logging

    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED

    world, drive = mine
    folder = run_dir(world, "disease") / "checkpoints"
    marker = "N3R5_RUN_LISTING"
    real = os.scandir

    def scandir(path="."):
        if Path(path) == folder:
            raise OSError(errno.EACCES, marker, str(path))
        return real(path)

    request = export_request(world, drive)
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(os, "scandir", scandir)
        error = _refused(request, READ_REFUSED[system_refusals.PERMISSION])
    assert (error.words, error.stage) == (
        f"the run {world.runs['disease']}'s checkpoints cannot be listed (permission to list "
        "it is denied).", "checking")
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1 and str(folder) in logged[0].getMessage()
    assert _export(request).path.name == request.name


@pytest.mark.parametrize("stage", ["receipt", "listing", "check", "digest_check"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_the_export_s_own_check_of_a_kept_source_whose_read_is_refused_says_its_class_step_alone(
        mine, monkeypatch, caplog, stage, errno_name):
    """**N3 fix round 5, P5-1** (BACKLOG 122; the probe of wt/n3's head b1b5ab66): the export
    job's own check of the kept HPO file (`_checked_sources`, `source_store.resolve_entry`)
    whose read the system refused raised reason ``kept_source``, so the end card said the
    store's "Ask the administrator …" and then "Get that source again in Datasets › Sources,
    then export again.", a Get the store refuses beside a refused read; and Details' Why
    redacted the words a second time ("<sources>a server path cannot be listed"). Now the
    refusal's reason is the read's class (`source_store.READ_REFUSED`), its words the store's
    fact (the class's step said once, by that reason), and the Why row keeps "<sources>/hpo/…".
    The store's read is logged once; the next export goes."""
    import logging

    from src.config import system_refusals
    from src.evaluation.package_transfer import record_refusal
    from src.kg.source_store import READ_REFUSED
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    digest = world.sources / "hpo" / world.digests["hpo"]
    kept = digest / "hp.obo"
    receipts = [p for p in digest.iterdir() if p.name.startswith("receipt-")]
    marker = f"N3R5_CHECK_{stage}_{errno_name}"
    code, refused = getattr(errno, errno_name), CLASSES[errno_name]
    real = {"open": Path.open, "iterdir": Path.iterdir, "lstat": Path.lstat,
            "is_dir": Path.is_dir}

    def opener(self, *args, **kwargs):
        if stage == "receipt" and self in receipts:
            raise OSError(code, marker, str(self))
        return real["open"](self, *args, **kwargs)

    def lister(self):
        if stage == "listing" and self == digest:
            raise OSError(code, marker, str(self))
        return real["iterdir"](self)

    def checker(self):
        if stage == "check" and self == kept:
            raise OSError(code, marker, str(self))
        return real["lstat"](self)

    def is_dir(self):
        if stage == "digest_check" and self == digest:
            raise OSError(code, marker, str(self))
        return real["is_dir"](self)

    request = export_request(world, drive)
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(Path, "open", opener)
        patched.setattr(Path, "iterdir", lister)
        patched.setattr(Path, "lstat", checker)
        patched.setattr(Path, "is_dir", is_dir)
        error = _refused(request, READ_REFUSED[refused])
    step = system_refusals.next_step(refused)
    assert error.stage == "checking"
    assert error.words.startswith("the kept HPO file cannot be used: "), error.words
    assert error.words.endswith(".") and step not in error.words, error.words
    assert [text for text in (marker, "Errno", "OSError") if text in error.words] == []
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
    recorded = _Recorded()
    record_refusal(recorded, error)
    card = _ended_card(drive, world.sources, recorded.items, "checking")
    assert card.count(step) == 1 and f"No package was written. {step}" in card, card
    assert [text for text in (marker, "Errno", "a server path", str(world.sources),
                              *pp.EXPORT_NEXT.values()) if text in card] == [], card
    if stage in ("listing", "digest_check"):
        # K01 part 2, fix round 5 (the fifth probe's F4, 2026-12-21): the digest folder is named
        # by the file it holds, never by its path ("<sources>/hpo/<sha256> cannot be …").
        assert ("Why The kept HPO file cannot be used: the directory for the hpo file "
                f"{world.digests['hpo'][:12]} cannot be") in card, card
    assert _export(request).path.name == request.name


@pytest.mark.parametrize("pair", [("EIO", "EACCES"), ("EMFILE", "EACCES"), ("EIO", "EIO")],
                         ids="+".join)
def test_the_export_s_own_check_of_a_kept_source_with_two_receipts_refused_says_each_step_once(
        mine, monkeypatch, caplog, pair):
    """**N3 fix round 7, P7-1** (BACKLOG 122; probe 7 of wt/n3's head 89c0f6fe, 2026-12-21):
    the kept HPO file has two receipts whose reads the system refuses by two classes. The
    export job's own check (`_checked_sources`) took the store's facts by a split of its words
    and raised with the first read's class alone, so its card and its last words said that
    class's step only, while Datasets › Sources and the export plan said both. Now the
    refusal keeps every distinct step from the store's field (`TransferRefused.steps`): its
    words the facts, its reason the first read's class, the last words (`refusal_words`) and
    the end card (the refusal item's ``steps``) each step once after them, the Why row none;
    each read logged once; the next export goes."""
    import logging
    import shutil

    from src.config import system_refusals
    from src.evaluation.package_transfer import record_refusal, refusal_words
    from src.kg.source_store import READ_REFUSED
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    digest = world.sources / "hpo" / world.digests["hpo"]
    [first] = digest.glob("receipt-*.json")
    second = first.with_name(first.name.replace("receipt-2", "receipt-3", 1))
    assert second != first
    shutil.copyfile(first, second)
    marker = "N3R7_CHECK_" + "_".join(pair)
    faults = {first: getattr(errno, pair[0]), second: getattr(errno, pair[1])}
    real_open = Path.open

    def opener(self, *args, **kwargs):
        if self in faults:
            raise OSError(faults[self], marker, str(self))
        return real_open(self, *args, **kwargs)

    classes = [CLASSES[name] for name in pair]
    steps = tuple(dict.fromkeys(system_refusals.next_step(refused) for refused in classes))
    facts = "; ".join(f"the receipt {receipt.name} cannot be read "
                      f"({system_refusals.words(refused, 'read')})"
                      for receipt, refused in zip((first, second), classes, strict=True))
    request = export_request(world, drive)
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(Path, "open", opener)
        error = _refused(request, READ_REFUSED[classes[0]])
    assert (error.words, error.stage) == (f"the kept HPO file cannot be used: {facts}.",
                                          "checking")
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 2, [rec.getMessage() for rec in caplog.records]
    recorded = _Recorded()
    record_refusal(recorded, error)
    card = _ended_card(drive, world.sources, recorded.items, "checking")
    assert f"No package was written. {' '.join(steps)}" in card, card
    assert [card.count(step) for step in steps] == [1] * len(steps), card
    assert refusal_words(error) == f"{error.words} {' '.join(steps)}"
    assert error.steps == steps
    shown = card + refusal_words(error) + json.dumps(recorded.items)
    assert ".;" not in shown and ".." not in shown, shown
    assert [text for text in (marker, "Errno", "OSError", *pp.EXPORT_NEXT.values())
            if text in shown] == []
    assert _export(request).path.name == request.name


@pytest.mark.parametrize("reads", [
    (("receipt", "EMFILE"), ("receipt", "EACCES"), ("check", "EIO")),
    (("receipt", "EIO"), ("receipt", "EACCES"), ("receipt", "EMFILE")),
    (("receipt", "EACCES"),) * 3],
    ids=lambda reads: "+".join(f"{what}-{name}" for what, name in reads))
def test_the_export_s_own_check_says_every_refused_read_of_a_kept_source_whole(
        mine, monkeypatch, caplog, reads):
    """**N3 fix round 8, P8-1** (BACKLOG 122; probe 8 of wt/n3's head 77439966, 2026-12-21):
    three reads of the kept HPO file the system refuses: three receipts, or two receipts and
    then the file's check (which fix round 7 says beside them). The export job's own check
    (`_checked_sources`) cut the store's facts at 300 characters (`_said`, the cap of a
    reader's own text), so the last read's fact was lost mid-word in the refusal's words, its
    item, the last words and the card's ✕ line and Why row, while that read's step was still
    said. The facts are the store's own words, one per read: said whole, then each distinct
    step once; each read logged once; the next export goes."""
    import logging
    import shutil

    from src.config import system_refusals
    from src.evaluation.package_transfer import record_refusal, refusal_words
    from src.kg.source_store import READ_REFUSED
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    digest = world.sources / "hpo" / world.digests["hpo"]
    [first] = digest.glob("receipt-*.json")
    kept = next(path for path in digest.iterdir() if not path.name.startswith("receipt-"))
    marker = "N3R8_CHECK"
    faults, facts, classes = {}, [], []
    for index, (what, name) in enumerate(reads):
        refused = CLASSES[name]
        if what == "check":
            path = kept
            facts.append(f"{kept.name} cannot be checked "
                         f"({system_refusals.words(refused, system_refusals.CHECK)})")
        else:
            path = first.with_name(first.name.replace("receipt-2", f"receipt-{index + 2}", 1))
            if index:
                shutil.copyfile(first, path)
            else:
                path = first
            facts.append(f"the receipt {path.name} cannot be read "
                         f"({system_refusals.words(refused, system_refusals.READ)})")
        faults[(what, path)] = getattr(errno, name)
        classes.append(refused)
    real = {"open": Path.open, "lstat": Path.lstat}

    def opener(self, *args, **kwargs):
        if ("receipt", self) in faults:
            raise OSError(faults["receipt", self], marker, str(self))
        return real["open"](self, *args, **kwargs)

    def checker(self):
        if ("check", self) in faults:
            raise OSError(faults["check", self], marker, str(self))
        return real["lstat"](self)

    steps = tuple(dict.fromkeys(system_refusals.next_step(refused) for refused in classes))
    words = f"the kept HPO file cannot be used: {'; '.join(facts)}."
    assert len(words) > 300, words
    request = export_request(world, drive)
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(Path, "open", opener)
        patched.setattr(Path, "lstat", checker)
        error = _refused(request, READ_REFUSED[classes[0]])
    assert (error.words, error.steps, error.stage) == (words, steps, "checking")
    assert refusal_words(error) == f"{words} {' '.join(steps)}"
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == len(reads), [rec.getMessage() for rec in caplog.records]
    recorded = _Recorded()
    record_refusal(recorded, error)
    assert recorded.items["refusal"]["reason"] == words
    card = _ended_card(drive, world.sources, recorded.items, "checking")
    assert f"✕ Not exported: {words} No package was written. {' '.join(steps)}" in card, card
    why = card.split(" Why ", 1)[1]
    assert why.startswith("The kept HPO file cannot be used: "), card
    assert [fact for fact in facts if fact[1:] not in why] == [], card
    assert [card.count(step) for step in steps] == [1] * len(steps), card
    shown = card + refusal_words(error) + json.dumps(recorded.items)
    assert [text for text in ("…", "\\u2026", marker, "Errno", "OSError") if text in shown] == []
    assert _export(request).path.name == request.name


#: A driver for the real command: every `os.open` of the file `N3_SERVED` refused with
#: ``OSError(N3_ERRNO, N3_MARK)``, as the service account meets a kept file it may stat but
#: not read (probe 5's `p5_export_tail.py`).
REFUSING_DRIVER = textwrap.dedent('''\
    import errno, os, runpy, sys
    sys.path.insert(0, {repo!r})
    served, mark = os.environ["N3_SERVED"], os.environ["N3_MARK"]
    code = getattr(errno, os.environ["N3_ERRNO"])
    real = os.open
    def opener(path, flags, *args, **kwargs):
        if str(path) == served:
            raise OSError(code, mark, str(path))
        return real(path, flags, *args, **kwargs)
    os.open = opener
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.mark.parametrize("errno_name", ["EIO", "EACCES"])
def test_the_command_says_a_kept_file_whose_open_the_system_refuses_by_its_class(
        mine, tmp_path, errno_name):
    """**N3 fix round 5, P5-2, through the real command** (BACKLOG 122; probe 5's
    `test_p5_export_command_with_a_kept_source_whose_open_is_refused`): the kept HPO file's
    open refused at the copy. The command's last words were "Not exported: <strerror>.",
    no refusal was recorded, and the end card, drawn from them, said the system's text with
    nothing logged. Now the last words are the copy's refusal by its class and the class's
    step, the progress holds it with the class's code, the card says it without the system's
    text, the output logs the file and the exception once (marked as said since the K01 part 2
    close-out, ID2-1, 2026-12-21: the job's tail keeps no line for it; until then one line
    naming its kind), and the same command without the fault exports."""
    from src.api.services import training_manager as tm
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from src.utils.job_progress import read_progress
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    request = export_request(world, drive)
    served, path = _served(world, "source")
    marker, refused = f"N3R5_CMD_{errno_name}", CLASSES[errno_name]
    driver = tmp_path / "refusing.py"
    driver.write_text(REFUSING_DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{request.job_id}.progress.json"
    done = subprocess.run([sys.executable, str(driver), *_argv(request, progress)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                          env=_env(N3_SERVED=str(served), N3_ERRNO=errno_name, N3_MARK=marker))
    said, step = system_refusals.words(refused, "read"), system_refusals.next_step(refused)
    words = f"{path} could not be read on this server ({said})."
    tail = tm.OutputTail(request.job_id)
    kept = [line for printed in done.stdout.splitlines() for line in tail.feed(printed)] + tail.close()
    assert done.returncode == 1, done.stdout[-3000:]
    assert kept[-1] == f"Not exported: {words} {step}", kept[-3:]
    assert [line for line in kept if marker in line] == [], kept
    assert done.stdout.count(marker) == 1 and str(served) in done.stdout, done.stdout[-3000:]
    state = read_progress(progress)
    item = state["items"]["refusal"]
    assert (item["level"], item["reason"], item["cause"]) == ("refused", words,
                                                              READ_REFUSED[refused]), item
    job = {"job_id": request.job_id, "kind": "package_export", "status": "failed",
           "started": "2026-12-20T07:40:00Z", "ended": "2026-12-20T07:45:00Z",
           "error_message": "Process exited with code 1\n\n--- Last output ---\n"
                            + "\n".join(kept[-3:]),
           "inputs": {"transfer_dir": str(drive), "sources_dir": str(world.sources)},
           "progress": {"stage": state["stage"], "items": state["items"]},
           "after_publish": False}
    card = _plain(pp.export_ended_html(pp._with_roots(job)))
    assert card.startswith(f"✕ Not exported: {words} No package was written. {step}"), card
    assert "Stage Copy the files" in card
    assert [text for text in (marker, "Errno", "Error", *pp.EXPORT_NEXT.values())
            if text in card] == [], card
    assert not any(drive.iterdir())
    again = subprocess.run([sys.executable, str(SCRIPT), *_argv(request, progress)],
                           capture_output=True, text=True, timeout=300, env=_env())
    assert again.returncode == 0, again.stderr[-2000:]


def test_the_command_in_process_says_a_kept_file_whose_open_finds_no_descriptor_by_its_class(
        mine, tmp_path, monkeypatch, capsys):
    """**N3 fix round 5, P5-2, the command's own `main` in this process, EMFILE** (BACKLOG
    122): the kept HPO file's open at the copy refused for want of a descriptor. The last
    words had been "Not exported: Too many open files."; now the copy's refusal by its class
    and the class's step, the progress holds the class's code, and the same `main` without
    the fault exports."""
    import runpy

    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from src.utils.job_progress import read_progress

    world, drive = mine
    request = export_request(world, drive)
    served, path = _served(world, "source")
    marker = "N3R5_CMD_EMFILE"
    real = os.open

    def opener(name, flags, *args, **kwargs):
        if str(name) == str(served):
            raise OSError(errno.EMFILE, marker, str(name))
        return real(name, flags, *args, **kwargs)

    main = runpy.run_path(str(SCRIPT), run_name="n3_export_package")["main"]
    progress = tmp_path / f"{request.job_id}.progress.json"
    capsys.readouterr()
    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opener)
        code = main(_argv(request, progress))
    out = capsys.readouterr()
    said = system_refusals.words(system_refusals.OPEN_FILES, "read")
    words = f"{path} could not be read on this server ({said})."
    assert code == 1, out
    assert out.err.strip().splitlines()[-1] == (
        f"Not exported: {words} {system_refusals.next_step(system_refusals.OPEN_FILES)}"), \
        out.err[-2000:]
    assert marker not in out.out and marker not in out.err.strip().splitlines()[-1]
    item = read_progress(progress)["items"]["refusal"]
    assert (item["reason"], item["cause"]) == (words, READ_REFUSED[system_refusals.OPEN_FILES])
    assert not any(drive.iterdir())
    assert main(_argv(request, tmp_path / "again.progress.json")) == 0


# ---------------------------------------------------------------------------
# N3 fix round 6 (BACKLOG 122): the export job's own check of the workspace, a read of
# its split_manifest.json or of its dataset record the system refuses
# ---------------------------------------------------------------------------
#: What the export's check says it could not read, by the read refused.
_CHECK_READS = {"manifest": "split_manifest.json in this workspace",
                "record": "the dataset record kg.provenance.json in this workspace"}


def _check_target(world, read: str) -> Path:
    from src.kg.provenance import PROVENANCE_FILENAME

    name = "split_manifest.json" if read == "manifest" else PROVENANCE_FILENAME
    return (Path(world.workspace) / name).resolve()


@pytest.mark.parametrize("read", ["manifest", "record"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES", "EPERM"])
def test_the_export_s_own_check_of_a_workspace_read_the_system_refuses_says_its_class(
        mine, monkeypatch, caplog, read, errno_name):
    """**N3 fix round 6, P6-1** (BACKLOG 122; the probe of wt/n3's head 5a6614b3,
    2026-12-20): the export job's own check of the workspace (`_checked_workspace`, through
    `verify_workspace`) took every exception for a workspace that fails its checks: a read of
    its split_manifest.json the system refused was "this workspace does not pass its own
    checks; Ref: PermissionError", a refused read of its dataset record (R2) R2's words cut
    at 300 characters before their step, both with reason ``not_exportable``, so the end card
    said "Rebuild the workspace, then export again.", which mends no refused read. Now the
    refusal is the read's at the check stage, by its class ("<file> in this workspace could
    not be read on this server (<class>)."), its reason the class's code, so the card says the
    class's step for the administrator and no other; logged once; the next export goes."""
    import logging

    from src.config import system_refusals
    from src.evaluation.package_transfer import record_refusal
    from src.kg.source_store import READ_REFUSED
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    target = _check_target(world, read)
    marker, refused = f"N3R6_CHECK_{read}_{errno_name}", CLASSES[errno_name]
    code, real = getattr(errno, errno_name), Path.open

    def opener(self, *args, **kwargs):
        if Path(self).resolve() == target:
            raise OSError(code, marker, str(self))
        return real(self, *args, **kwargs)

    request = export_request(world, drive)
    caplog.clear()
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(Path, "open", opener)
        error = _refused(request, READ_REFUSED[refused])
    said, step = system_refusals.words(refused, "read"), system_refusals.next_step(refused)
    words = f"{_CHECK_READS[read]} could not be read on this server ({said})."
    assert (error.words, error.stage) == (words, "checking"), error.words
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1 and str(target) in logged[0].getMessage(), \
        [rec.getMessage() for rec in caplog.records]
    recorded = _Recorded()
    record_refusal(recorded, error)
    card = _ended_card(drive, world.sources, recorded.items, "checking")
    assert card.startswith(f"✕ Not exported: {words} No package was written. {step}"), card
    assert card.count(step) == 1, card
    assert [text for text in (marker, "Errno", "Error", "does not pass", "a server path",
                              *pp.EXPORT_NEXT.values()) if text in card] == [], card
    assert _export(request).path.name == request.name


#: A driver for the real command: every `Path.open` of the file `N3_TARGET` refused with
#: ``OSError(N3_ERRNO, N3_MARK)``, as the service account meets a workspace file it may not
#: read (probe 6's `p6_export_check_tail.py`).
CHECK_REFUSING_DRIVER = textwrap.dedent('''\
    import errno, os, runpy, sys
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    target, mark = Path(os.environ["N3_TARGET"]).resolve(), os.environ["N3_MARK"]
    code = getattr(errno, os.environ["N3_ERRNO"])
    real = Path.open
    def opener(self, *args, **kwargs):
        if Path(self).resolve() == target:
            raise OSError(code, mark, str(self))
        return real(self, *args, **kwargs)
    Path.open = opener
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.mark.parametrize("read", ["manifest", "record"])
@pytest.mark.parametrize("errno_name", ["EIO", "EACCES"])
def test_the_command_says_a_workspace_read_its_check_meets_refused_by_its_class(
        mine, tmp_path, read, errno_name):
    """**N3 fix round 6, P6-1, through the real command** (BACKLOG 122; probe 6's
    `test_p6_export_command_check_of_the_workspace_read_refused`): the workspace's
    split_manifest.json or dataset record read refused at the job's check. The last words
    were "Not exported: this workspace does not pass its own checks; Ref: OSError" (or R2's
    words, absolute paths and all, cut), the recorded reason ``not_exportable`` and the card's
    step "Rebuild the workspace, then export again.". Now the last words are the read's
    refusal by its class and the class's step, the progress holds the class's code, the card
    says the class's step alone, the marker is only in the logged traceback, and the same
    command without the fault exports."""
    from src.api.services import training_manager as tm
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from src.utils.job_progress import read_progress
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    world, drive = mine
    request = export_request(world, drive)
    target = _check_target(world, read)
    marker, refused = f"N3R6_CMD_{read}_{errno_name}", CLASSES[errno_name]
    driver = tmp_path / "check_refusing.py"
    driver.write_text(CHECK_REFUSING_DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{request.job_id}.progress.json"
    done = subprocess.run([sys.executable, str(driver), *_argv(request, progress)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                          env=_env(N3_TARGET=str(target), N3_ERRNO=errno_name, N3_MARK=marker))
    said, step = system_refusals.words(refused, "read"), system_refusals.next_step(refused)
    words = f"{_CHECK_READS[read]} could not be read on this server ({said})."
    tail = tm.OutputTail(request.job_id)
    kept = [line for printed in done.stdout.splitlines() for line in tail.feed(printed)] + tail.close()
    assert done.returncode == 1, done.stdout[-3000:]
    assert kept[-1] == f"Not exported: {words} {step}", kept[-3:]
    assert [line for line in kept if marker in line] == [], kept
    assert done.stdout.count(marker) == 1, done.stdout[-3000:]
    state = read_progress(progress)
    item = state["items"]["refusal"]
    assert (item["level"], item["reason"], item["cause"]) == ("refused", words,
                                                              READ_REFUSED[refused]), item
    job = {"job_id": request.job_id, "kind": "package_export", "status": "failed",
           "started": "2026-12-20T07:40:00Z", "ended": "2026-12-20T07:45:00Z",
           "error_message": "Process exited with code 1\n\n--- Last output ---\n"
                            + "\n".join(kept[-3:]),
           "inputs": {"transfer_dir": str(drive), "sources_dir": str(world.sources)},
           "progress": {"stage": state["stage"], "items": state["items"]},
           "after_publish": False}
    card = _plain(pp.export_ended_html(pp._with_roots(job)))
    assert card.startswith(f"✕ Not exported: {words} No package was written. {step}"), card
    assert "Stage Check what is exported" in card and card.count(step) == 1, card
    assert [text for text in (marker, "Errno", "Error", "does not pass",
                              *pp.EXPORT_NEXT.values()) if text in card] == [], card
    assert not any(drive.iterdir())
    again = subprocess.run([sys.executable, str(SCRIPT), *_argv(request, progress)],
                           capture_output=True, text=True, timeout=300, env=_env())
    assert again.returncode == 0, again.stderr[-2000:]


@pytest.mark.parametrize("refused", ["copy", "manifest", "record"])
def test_a_refusal_the_export_says_by_its_class_gets_no_unexpected_line_in_its_tail(
        mine, tmp_path, refused):
    """**K01 part 2 close-out, ID2-1** (BACKLOG 123, 2026-12-21; fix round 4's I, the same
    root): a step of the export the system refused is said by its class
    (`package_transfer.refused_by_system`: the kept file's copy, the check's read of
    split_manifest.json; `artifacts.verify_dataset_record`: the dataset record's), and its
    exception was logged with its traceback unmarked, so the job's output tail
    (`training_manager.OutputTail`, which every reader of the job takes: its record, status
    and card) said "An unexpected error … Ref: PermissionError" beside the class's words, and
    the log record's own line named the refused file by its server path. Both are marked as
    said now (`system_refusals.SAID`): the tail keeps the export's words alone; the output
    keeps the record and its traceback after `SAID_MARK` for the service log."""
    from src.api.services import training_manager as tm
    from src.utils.logger import SAID_MARK, TRACEBACK_MARK

    world, drive = mine
    request = export_request(world, drive)
    marker = f"ID2_1_{refused}"
    if refused == "copy":
        served, _member = _served(world, "source")
        source, env = REFUSING_DRIVER, {"N3_SERVED": str(served)}
    else:
        served = _check_target(world, refused)
        source, env = CHECK_REFUSING_DRIVER, {"N3_TARGET": str(served)}
    driver = tmp_path / "refusing.py"
    driver.write_text(source.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{request.job_id}.progress.json"
    done = subprocess.run([sys.executable, str(driver), *_argv(request, progress)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                          env=_env(N3_ERRNO="EACCES", N3_MARK=marker, **env))
    tail = tm.OutputTail(request.job_id)
    kept = [line for printed in done.stdout.splitlines()
            for line in tail.feed(printed)] + tail.close()
    assert done.returncode == 1, done.stdout[-3000:]
    assert kept[-1].startswith("Not exported: ") and "permission to read it is denied" in kept[-1]
    assert [line for line in kept if tm.is_unexpected_output_line(line)] == [], kept
    assert [line for line in kept if str(served) in line or marker in line] == [], kept
    named = [line for line in done.stdout.splitlines() if str(served) in line or marker in line]
    assert named and all(line.startswith(SAID_MARK) for line in named), named
    assert not any(line.startswith(TRACEBACK_MARK) for line in done.stdout.splitlines())
