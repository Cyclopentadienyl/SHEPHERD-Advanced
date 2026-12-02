"""A package import: a new workspace, a reused one, and every hostile package refused (CPU).

`docs/working/packages/SPEC.md` §C, §G.1 and §G.2 (the package round,
2026-12-01). Server A is the production path's own
(`tests/fixtures/package_world.py`: the synthetic sources in a store, a
workspace built from them, a base with a disease and a gene child), and its
packages are written by the real export. Server B is a pair of empty folders
(a workspaces root, a source files folder). A hostile package is made from a
good one (`restamp`, `drop`, `write_record`), so the record agrees with the
bytes wherever a reader, not the record, must refuse.

**The hostile packages of §G.2 run through the real command**
(`scripts/import_package.py`, a child with a real progress file) under a
driver that records every call to the readers the import makes
(`read_split_manifest`, `verify_workspace`, `read_gene_fixture`,
`read_checkpoint`, `read_model_record`, the sources' `verify_source`): each is
refused with its words, exit 1, B's folders unchanged, and the readers called
only where the table says a reader refuses.

Module: tests/unit/test_package_import.py
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import signal
import socket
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
    LAYOUT,
    build_world,
    drop,
    export,
    record_of,
    record_sha,
    restamp,
    run_dir,
    sha,
    tree,
    write_record,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "import_package.py"
JOB = "package_import-20261201-000000-f0f0f0"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Server A with a base, a disease and a gene child (the gene child
    derives the workspace's gene fixture)."""
    return build_world(tmp_path_factory.mktemp("server-a"), tasks=("disease", "gene"),
                       fixture=False)


@pytest.fixture(scope="module")
def made(world, tmp_path_factory):
    """A's packages, each written once by the real export: the disease child
    with its sources (``model``), the gene child without (``gene``), and the
    workspace alone (``workspace``)."""
    drive = tmp_path_factory.mktemp("drive")
    return {
        "model": export(world, drive, name="model", task="disease"),
        "gene": export(world, drive, name="gene", task="gene", sources=False,
                       job_id="package_export-20261201-000000-e1e1e1"),
        "workspace": export(world, drive, name="workspace", task=None, sources=False,
                            job_id="package_export-20261201-000000-e2e2e2"),
    }


@pytest.fixture
def drive(tmp_path):
    folder = tmp_path / "drive"
    folder.mkdir()
    return folder


@pytest.fixture
def pkg(made, drive):
    """A package copied onto this test's drive, to read or to make hostile."""
    def copy(kind: str = "model") -> Path:
        return Path(shutil.copytree(made[kind], drive / made[kind].name, symlinks=True))
    return copy


@pytest.fixture
def b(tmp_path):
    """Server B: an empty workspaces root and source files folder."""
    root, sources = tmp_path / "b" / "workspaces", tmp_path / "b" / "sources"
    root.mkdir(parents=True)
    sources.mkdir()
    return root, sources


def _request(package: Path, b, **changes):
    from src.evaluation.package_transfer import ImportRequest

    root, sources = b
    request = ImportRequest(package_dir=package, manifest_sha256=record_sha(package),
                            device=os.stat(package.parent).st_dev, workspaces_root=root,
                            name="fixture", into=None, sources_dir=sources, job_id=JOB)
    return replace(request, **changes)


def _import(package: Path, b, progress=None, **changes):
    from src.evaluation.package_transfer import import_package

    return import_package(_request(package, b, **changes), progress=progress)


def _untouched(b):
    root, sources = b
    assert os.listdir(root) == [], os.listdir(root)
    assert os.listdir(sources) == [], os.listdir(sources)


class _Said:
    """A job's progress that keeps what the import said: its stages, and
    each item's last level."""

    def __init__(self):
        self.stages, self.items = [], {}

    def stage(self, name, **_kwargs):
        self.stages.append(name)

    def advance(self, *_args, **_kwargs):
        pass

    def item(self, key, level, **_kwargs):
        self.items[key] = level

    def check_parent(self):
        pass


@pytest.fixture
def sigint_kept():
    """The process's SIGINT handler put back after a test whose import
    committed with a progress: a commit's hold stays for the rest of a
    child's life (`workspace_build.hold_cancel`), here the test process's."""
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)


def _refused(package, b, reason, *words, **changes):
    from src.evaluation.package_transfer import TransferRefused

    with pytest.raises(TransferRefused) as caught:
        _import(package, b, **changes)
    assert caught.value.reason == reason, caught.value.words
    for part in words:
        assert part in caught.value.words, caught.value.words
    return caught.value


def _bump(payload_path: Path, change) -> bytes:
    """`payload_path`'s checkpoint with its payload changed by `change`, as
    bytes (a test's own torch.save: what another training would have
    written)."""
    import io

    import torch

    payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    change(payload)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _member(package: Path, task_run: str, name: str) -> str:
    return f"runs/{LAYOUT}/{task_run}/checkpoints/{name}"


# ---------------------------------------------------------------------------
# A new workspace
# ---------------------------------------------------------------------------
def test_a_new_workspace_is_the_dataset_and_its_models_byte_for_byte(world, pkg, b):
    from src.evaluation.workspace_check import verify_workspace
    from src.kg.package_format import read_import_records, read_manifest
    from src.utils.checkpoint_paths import read_run_checkpoints

    package = pkg()
    result = _import(package, b)
    root, _sources = b
    ws = root / "fixture"
    assert (result.workspace, result.created) == ("fixture", True)
    _bound, _cohorts, digests, _record = verify_workspace(ws)
    assert digests["split_manifest.json"] == world.fingerprint
    manifest = read_manifest(package)
    for member in manifest.members:
        if member.path.startswith("workspace/"):
            here = ws / member.path[len("workspace/"):]
            assert sha(here) == sha(world.workspace / member.path[len("workspace/"):]), here
        elif member.path.startswith("runs/"):
            assert sha(ws / member.path) == sha(world.workspace / member.path), member.path
    listed = {(Path(e.path).parent.parent.name, Path(e.path).name): e.sha256
              for e in read_run_checkpoints(ws, LAYOUT, within=ws)}
    for task in ("base", "disease"):
        for path in (run_dir(world, task) / "checkpoints").glob("*.pt"):
            assert listed[(world.runs[task], path.name)] == sha(path)
    assert {(layout, run) for layout, run, _state in result.runs} == {
        (LAYOUT, world.runs["base"]), (LAYOUT, world.runs["disease"])}
    records = read_import_records(ws)
    assert [r["job_id"] for r in records] == [JOB]
    assert records[0]["workspace"] == "new" and records[0]["package"]["name"] == "model"
    assert not [n for n in os.listdir(root) if n.startswith(".")]
    assert not (ws / ".incoming").exists()


def test_source_files_are_kept_with_this_servers_receipts(world, pkg, b):
    from src.kg import source_store

    package = pkg()
    result = _import(package, b)
    _root, sources = b
    assert {role: state for role, state, _why in result.sources} == dict.fromkeys(world.digests, "added")
    for role, digest in world.digests.items():
        entry = source_store.resolve_entry(sources, role, digest)
        receipt = entry.receipts[-1]
        assert receipt.method == "server_file" and receipt.job_id == JOB
        assert receipt.locator == f"model/sources/{entry.path.name}"
        assert source_store.is_package_locator(receipt.locator)
        assert receipt.counts and receipt.acquired_at.startswith("20")
    assert os.listdir(sources) == sorted(os.listdir(sources))
    assert ".incoming" not in os.listdir(sources)


def test_without_a_source_files_folder_the_workspace_and_models_are_added(pkg, b):
    package = pkg()
    result = _import(package, b, sources_dir=None)
    assert result.created and {state for _l, _n, state in result.runs} == {"added"}
    assert {(state, why) for _role, state, why in result.sources} == {
        ("not_kept", "no source files folder is set")}


def test_a_source_file_its_reader_refuses_is_not_kept_and_the_import_goes_on(pkg, b):
    """hp.obo holding annotation rows: refused by the build's own reader,
    not kept, and the workspace and its models are added (exit 0)."""
    package = pkg()
    restamp(package, "sources/hp.obo", (package / "sources" / "phenotype.hpoa").read_bytes())
    done = _run_command(_argv(_request(package, b)))
    assert done.returncode == 0, done.stderr[-2000:]
    assert "HPO: not kept." in done.stdout
    root, sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert not (sources / "hpo").exists() and (sources / "mondo").is_dir()


def test_a_drive_replaced_since_the_preview_is_refused(pkg, b):
    package = pkg()
    request = _request(package, b)
    error = _refused(package, b, "drive_gone", "the drive was removed or replaced.",
                     device=request.device + 1)
    assert error.stage == "reading"
    _untouched(b)


def test_a_record_changed_since_its_preview_is_refused(pkg, b):
    package = pkg()
    request = _request(package, b)
    record = record_of(package)
    record["created_at"] = "2026-12-01T00:00:00Z"
    write_record(package, record)
    _refused(package, b, "package_changed", "the package changed since it was read",
             manifest_sha256=request.manifest_sha256)
    _untouched(b)


def test_an_import_record_that_cannot_hold_a_value_refuses_before_anything_is_kept(
        made, drive, b):
    """P3-R4: a package in a folder whose name the import record cannot hold
    (more than 200 characters; a drive allows 255) is refused in words at
    ``reading``, before any source file is kept or anything is copied."""
    package = Path(shutil.copytree(made["model"], drive / ("p" * 210), symlinks=True))
    error = _refused(package, b, "usage", "the record of this import cannot be written",
                     "package.name")
    assert error.stage == "reading"
    _untouched(b)


def test_a_source_files_folder_that_cannot_be_written_keeps_no_source_and_imports(
        pkg, b, monkeypatch):
    """P3-R5 (decision 9, C.2): a source files folder that cannot be written
    when the job runs (its staging cannot be made) marks each source not
    kept, with why, and the workspace and its models are added."""
    root, sources = b
    real = Path.mkdir

    def read_only(self, *args, **kwargs):
        if sources / ".incoming" in (self, *self.parents):
            raise OSError(errno.EROFS, "Read-only file system", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", read_only)
    result = _import(pkg(), b)
    assert result.created and {state for _l, _n, state in result.runs} == {"added"}
    assert {state for _role, state, _why in result.sources} == {"not_kept"}
    assert all("Read-only file system" in why for _role, _state, why in result.sources), \
        result.sources
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert os.listdir(sources) == []


# ---------------------------------------------------------------------------
# Into a workspace already here
# ---------------------------------------------------------------------------
def test_into_the_same_dataset_adds_models_and_a_missing_fixture_and_no_second_workspace(
        world, pkg, b):
    from src.kg.package_format import read_import_records

    _import(pkg("workspace"), b, name="fixture")
    root, _sources = b
    ws = root / "fixture"
    shutil.rmtree(ws / "derived")
    before = tree(ws)
    result = _import(pkg("gene"), b, name=None, into="fixture",
                     job_id="package_import-20261201-000000-f1f1f1")
    assert (result.created, result.fixture) == (False, "added")
    assert {state for _l, _n, state in result.runs} == {"added"}
    assert os.listdir(root) == ["fixture"]
    after = tree(ws)
    assert {k: v for k, v in after.items() if k in before} == before
    for name in ("task_fixture.json", "train_samples.json", "val_samples.json"):
        assert after[f"derived/gene_fixture/{name}"] == sha(
            world.workspace / "derived" / "gene_fixture" / name)
    assert (ws / "runs" / LAYOUT / world.runs["gene"] / "checkpoints" / "last.pt").is_file()
    assert [r["job_id"] for r in read_import_records(ws)] == [
        "package_import-20261201-000000-f1f1f1", JOB]
    assert not (ws / ".incoming").exists()


def test_an_identical_run_is_already_here_and_nothing_changes(pkg, b):
    package = pkg()
    _import(package, b)
    root, sources = b
    before, kept = tree(root), tree(sources)
    result = _import(package, b, name=None, into="fixture",
                     job_id="package_import-20261201-000000-f2f2f2")
    assert {state for _l, _n, state in result.runs} == {"already_here"}
    assert {state for _r, state, _w in result.sources} == {"already_kept"}
    assert result.fixture == "already_here"  # the same three digests here
    assert tree(root) == before and tree(sources) == kept


def test_another_run_of_the_same_name_refuses_before_any_run_is_published(world, pkg, b):
    _import(pkg("workspace"), b)
    root, _sources = b
    ws = root / "fixture"
    theirs = ws / "runs" / LAYOUT / world.runs["base"] / "checkpoints"
    theirs.mkdir(parents=True)
    shutil.copy(run_dir(world, "base") / "checkpoints" / "last.pt", theirs / "last.pt")
    before = tree(ws)
    error = _refused(pkg("gene"), b, "run_conflict",
                     f"another run of this name is here: {world.runs['base']}. Nothing is "
                     "replaced.", name=None, into="fixture")
    assert error.stage == "workspace"
    assert tree(ws) == before


def test_a_differing_fixture_here_refuses_the_gene_run_by_name(world, pkg, b):
    from src.kg.task_fixture import FIXTURE_DIR

    _import(pkg("workspace"), b)
    root, _sources = b
    ws = root / "fixture"
    record = ws / FIXTURE_DIR / "task_fixture.json"
    data = json.loads(record.read_text())
    data["note"] = "derived again here"
    record.write_text(json.dumps(data))
    before = tree(ws)
    error = _refused(pkg("gene"), b, "run", world.runs["gene"], "task_fixture",
                     name=None, into="fixture")
    assert error.stage == "models"
    assert tree(ws) == before


@pytest.mark.parametrize("here", ["differs", "unreadable"])
def test_a_fixture_here_that_is_not_the_packages_is_not_written_nor_said_as_here(
        world, pkg, b, sigint_kept, here):
    """P3-R3 (C.2): the package's fixture is compared with the one here by
    its three digests. One that differs, or cannot be read here, is neither
    written nor said to be here: with no gene or patients-like-me run, the
    import goes on and says nothing of the fixture (its record: ``none``)."""
    from src.kg.package_format import read_import_records
    from src.kg.task_fixture import FIXTURE_DIR

    job = "package_import-20261201-000000-f4f4f4"
    _import(pkg("workspace"), b)
    root, _sources = b
    ws = root / "fixture"
    record = ws / FIXTURE_DIR / "task_fixture.json"
    if here == "differs":
        data = json.loads(record.read_text())
        data["note"] = "derived again here"
        record.write_text(json.dumps(data))
    else:
        record.write_text("{")
    fixture_before = {name: sha(ws / FIXTURE_DIR / name)
                      for name in os.listdir(ws / FIXTURE_DIR)}
    said = _Said()
    result = _import(pkg(), b, progress=said, name=None, into="fixture", sources_dir=None,
                     job_id=job)
    assert {state for _l, _n, state in result.runs} == {"added"}
    assert result.fixture == "none"
    assert "fixture" not in said.items, said.items
    (imported,) = [r for r in read_import_records(ws) if r["job_id"] == job]
    assert imported["fixture"] == "none"
    assert {name: sha(ws / FIXTURE_DIR / name)
            for name in os.listdir(ws / FIXTURE_DIR)} == fixture_before


# ---------------------------------------------------------------------------
# What a reader refuses, by name; nothing published
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("role", ["kg", "split_manifest", "task_fixture"])
def test_a_checkpoint_recording_another_input_is_refused(world, pkg, b, role):
    package = pkg("gene")
    path = _member(package, world.runs["gene"], "model-00-1.0000.pt")
    if not (package / path).exists():
        path = next(p for p in record_of(package)["files"]
                    if p["path"].startswith(f"runs/{LAYOUT}/{world.runs['gene']}/checkpoints/")
                    and not p["path"].endswith("last.pt"))["path"]

    def change(payload):
        payload["training_input_digests"][role] = "0" * 64

    restamp(package, path, _bump(package / path, change))
    error = _refused(package, b, "run", world.runs["gene"], role, sources_dir=None)
    assert error.stage == "models"
    _untouched(b)


def test_a_file_written_before_the_model_spec_is_refused(world, pkg, b):
    from tests.fixtures.registered_cohort import write_checkpoint_without_model_spec

    package = pkg()
    path = _member(package, world.runs["disease"], "last.pt")
    scratch = package.parent / "scratch.pt"
    write_checkpoint_without_model_spec(scratch, data_dir=world.workspace)
    restamp(package, path, scratch.read_bytes())
    scratch.unlink()
    _refused(package, b, "run", "last.pt, whose record this version cannot read")
    _untouched(b)


def test_a_missing_best_k_sibling_is_refused(world, pkg, b):
    package = pkg()
    best = next(p.name for p in (run_dir(world, "disease") / "checkpoints").glob("model-*.pt"))
    drop(package, _member(package, world.runs["disease"], best))
    _refused(package, b, "run", f"names {best}, which the run does not hold")
    _untouched(b)


def _another_family(payload):
    payload["family_id"] = "20261001-000000_base_zzzzzz"


def _best_k_digest(payload):
    payload["callbacks"]["model_checkpoint"]["best_k"][0]["sha256"] = "cd" * 32


def _parent_digest(payload):
    payload["parent"]["sha256"] = "ab" * 32


#: (case, the checkpoint changed, how, the words of `_run_problem`'s guard).
#: A best file saved again under another family also has another digest than
#: the one ``last.pt``'s best-k names, so the named-file guard would refuse it
#: too; ``last.pt``, whose digest no record of the package names, is stopped
#: by the family guard alone (recheck P3R-N1).
DISAGREEING = [
    ("one family, a named file", "model-*.pt", _another_family,
     "its files belong to more than one family"),
    ("one family alone", "last.pt", _another_family, "its files belong to more than one family"),
    ("a named best-k digest", "last.pt", _best_k_digest, "with another digest than the file's"),
    ("the parent's digest", "last.pt", _parent_digest,
     "last.pt was continued from a file its parent run {base} does not hold"),
]


@pytest.mark.parametrize("case, name, change, words", DISAGREEING,
                         ids=[case for case, *_ in DISAGREEING])
def test_a_run_whose_files_disagree_is_refused_by_its_guard(world, pkg, b, case, name, change,
                                                           words):
    """P3-R2 (C.3 step 4.4): each of `_run_problem`'s guards, a package whose
    record agrees with its bytes (`restamp`) and whose checkpoint each reader
    passes: one family across the run's files (once where nothing else
    disagrees), a best-k file named with another digest than the one held, a
    parent run carried that does not hold the file its child names."""
    package = pkg()
    run = world.runs["disease"]
    folder = package / "runs" / LAYOUT / run / "checkpoints"
    target = sorted(folder.glob(name))[0]
    path = _member(package, run, target.name)
    restamp(package, path, _bump(target, change))
    error = _refused(package, b, "run", f"the run {run} does not agree with itself",
                     words.format(base=world.runs["base"]))
    assert error.stage == "models"
    _untouched(b)


def test_an_earlier_best_file_may_name_one_pruned_since(world, pkg, b):
    """`ModelCheckpoint` saves a new best file before it prunes, so a best
    file's record can name one deleted the same epoch: only ``last.pt``'s
    best-k list (written after the pruning) and early stopping's best
    weights must be held (Deviations, lane P3, C.3 step 4.4)."""
    from src.kg.package_format import MANIFEST_NAME, Member, encode_manifest, read_manifest

    package = pkg()
    run = world.runs["disease"]
    last = package / _member(package, run, "last.pt")

    def names_a_pruned_file(payload):
        payload["callbacks"]["model_checkpoint"]["best_k"] = [
            {"file": "model-00-0.0001.pt", "value": 0.0001, "epoch": 0, "sha256": "4" * 64}]

    # A best file of a later epoch, which no other record names, naming one
    # pruned since: it travels with the run as listed.
    data = _bump(last, names_a_pruned_file)
    path = _member(package, run, "model-07-0.9000.pt")
    (package / path).write_bytes(data)
    manifest = read_manifest(package)
    entry = next(c for r in manifest.runs if r.name == run for c in r.checkpoints
                 if c.file == "last.pt")
    record = encode_manifest(replace(
        manifest, sha256="",
        members=tuple(sorted((*manifest.members, Member(path, len(data), sha(data))),
                             key=lambda member: member.path)),
        runs=tuple(replace(r, checkpoints=(*r.checkpoints, replace(
            entry, file="model-07-0.9000.pt", sha256=sha(data)))) if r.name == run else r
            for r in manifest.runs)))
    (package / MANIFEST_NAME).write_bytes(record)
    result = _import(package, b)
    assert {state for _l, _n, state in result.runs} == {"added"}
    root, _sources = b
    assert (root / "fixture" / path).is_file()


def test_no_checkpoint_is_unpickled_before_its_digest_and_only_weights_only(world, pkg, b,
                                                                           monkeypatch):
    import torch

    import src.evaluation.package_transfer as pt

    package = pkg()
    path = _member(package, world.runs["disease"], "last.pt")
    data = bytearray((package / path).read_bytes())
    data[len(data) // 2] ^= 1
    (package / path).unlink()
    (package / path).write_bytes(bytes(data))  # same size, another digest
    loads, read = [], []
    real_load, real_read = torch.load, pt.read_checkpoint
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(k) or real_load(*a, **k))
    monkeypatch.setattr(pt, "read_checkpoint",
                        lambda p, **k: read.append((str(p), k)) or real_read(p, **k))
    _refused(package, b, "differs", f"{path} does not match the package: its checksum "
                                    "(SHA-256) differs")
    assert read, "the base's checkpoints were read before the child's"
    assert not [path for path, _k in read if world.runs["disease"] in path]
    assert all(k["weights_only"] is True and k["expected_sha256"] for _p, k in read), read
    assert loads and all(call.get("weights_only") is True for call in loads), loads
    _untouched(b)


def test_the_import_record_is_written_and_never_read_by_a_check(pkg, b, monkeypatch):
    import src.kg.package_format as pf

    def never(*args, **kwargs):
        raise AssertionError("an import record was read")

    real = pf.read_import_records
    monkeypatch.setattr(pf, "read_import_records", never)
    _import(pkg(), b)
    root, _sources = b
    monkeypatch.setattr(pf, "read_import_records", real)
    (record,) = real(root / "fixture")
    assert record["job_id"] == JOB and {r["state"] for r in record["runs"]} == {"added"}
    assert {s["state"] for s in record["sources"]} == {"added"}


def test_a_fifo_swapped_in_after_the_scan_is_refused_without_blocking(pkg, b, monkeypatch):
    import src.evaluation.package_transfer as pt

    package = pkg()
    real = pt.scan_package

    def then_swapped(directory):
        scan = real(directory)
        target = Path(directory) / "workspace" / "num_nodes.json"
        target.unlink()
        os.mkfifo(target)
        return replace(scan)

    monkeypatch.setattr(pt, "scan_package", then_swapped)
    started = time.monotonic()
    _refused(package, b, "unreadable", "workspace/num_nodes.json is not a file")
    assert time.monotonic() - started < 60
    _untouched(b)


def test_extra_files_and_a_hard_link_are_taken_as_listed(world, pkg, b):
    from tests.fixtures.opens import count_opens

    package = pkg()
    (package / "._kg.json").write_bytes(b"\0\0finder")
    (package / "workspace" / "._kg.json").write_bytes(b"\0\0finder")
    (package / ".DS_Store").write_bytes(b"\0")
    other = package.parent / "elsewhere.json"
    os.link(package / "workspace" / "num_nodes.json", other)  # a hard link: one file
    with count_opens() as opens:
        result = _import(package, b)
    assert result.created
    for path in (package / "._kg.json", package / "workspace" / "._kg.json",
                 package / ".DS_Store"):
        assert opens.opens(path) == 0, path


# ---------------------------------------------------------------------------
# §G.2 through the command: refused before any reader parses a member,
# nothing published
# ---------------------------------------------------------------------------
#: The import command under a driver that records each call to the readers
#: the import makes, as (reader, file name), into the file SPY names.
SPY = textwrap.dedent('''
    import atexit, json, os, runpy, sys
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    import src.evaluation.package_transfer as pt
    import src.kg.acquire as acquire
    calls = []
    def spy(name, real):
        def called(*args, **kwargs):
            calls.append([name, Path(str(args[0])).name if args else None])
            return real(*args, **kwargs)
        return called
    for name in ("read_split_manifest", "verify_workspace", "read_gene_fixture",
                 "read_checkpoint", "read_model_record", "read_workspace_build"):
        setattr(pt, name, spy(name, getattr(pt, name)))
    acquire.verify_source = spy("verify_source", acquire.verify_source)
    atexit.register(lambda: Path(os.environ["SPY"]).write_text(json.dumps(calls)))
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def _argv(request, progress=None):
    args = ["--package-dir", str(request.package_dir),
            "--manifest-sha256", request.manifest_sha256,
            "--workspaces-root", str(request.workspaces_root), "--job-id", request.job_id]
    if request.device is not None:
        args += ["--device", str(request.device)]
    args += ["--name", request.name] if request.name else ["--into", request.into]
    if request.sources_dir is not None:
        args += ["--sources-dir", str(request.sources_dir)]
    if progress is not None:
        args += ["--progress-file", str(progress)]
    return args


def _env(**extra):
    env = {**os.environ, **extra}
    env.pop("SHEPHERD_JOB_OWNER_PID", None)
    return env


def _run_command(args, *, script=SCRIPT, **env):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True,
                          timeout=300, env=_env(**env))


def _link_member(package):
    target = package / "workspace" / "num_nodes.json"
    target.unlink()
    target.symlink_to("/etc/passwd")


def _link_workspace(package):
    moved = package.parent / "elsewhere"
    os.rename(package / "workspace", moved)
    (package / "workspace").symlink_to(moved)


def _fifo(package):
    target = package / "workspace" / "num_nodes.json"
    target.unlink()
    os.mkfifo(target)


def _socket(package):
    folder = package / "workspace"
    (folder / "num_nodes.json").unlink()
    here = os.getcwd()
    os.chdir(folder)
    try:
        sock = socket.socket(socket.AF_UNIX)
        sock.bind("num_nodes.json")
        sock.close()
    finally:
        os.chdir(here)


def _missing(package):
    (package / "workspace" / "val_samples.json").unlink()


def _truncated(package):
    target = package / "workspace" / "kg.json"
    data = target.read_bytes()
    target.unlink()
    target.write_bytes(data[: len(data) // 2])


def _wrong_digest(package):
    target = package / "workspace" / "kg.json"
    data = bytearray(target.read_bytes())
    data[-3] ^= 1
    target.unlink()
    target.write_bytes(bytes(data))


def _record(change):
    def apply(package):
        record = record_of(package)
        change(record)
        write_record(package, record)
    return apply


def _listed(path):
    def change(record):
        record["files"].append({"path": path, "size": 1, "sha256": "0" * 64})
        record["files"].sort(key=lambda entry: entry["path"])
    return _record(change)


def _renamed(path):
    def change(record):
        record["files"][0]["path"] = path
        record["files"].sort(key=lambda entry: entry["path"])
    return _record(change)


def _twins(package):
    def change(record):
        entry = next(e for e in record["files"] if e["path"] == "workspace/kg.json")
        record["files"].append({**entry, "path": "workspace/KG.json"})
        record["files"].sort(key=lambda entry: entry["path"])
    _record(change)(package)


def _raw(data: bytes):
    def apply(package):
        write_record(package, raw=data)
    return apply


def _deep(package):
    write_record(package, raw=b"[" * 10_000 + b"]" * 10_000)


def _fingerprint(package):
    def change(record):
        record["workspace"]["fingerprint"] = "1" * 64
    _record(change)(package)


def _tampered_manifest(package):
    path = "workspace/split_manifest.json"
    data = json.loads((package / path).read_text())
    data["artifacts"]["train_samples"] = "2" * 64
    restamp(package, path, (json.dumps(data, indent=2) + "\n").encode())


def _weights_only(package, world):
    from tests.fixtures.registered_cohort import write_checkpoint_without_model_spec

    path = f"runs/{LAYOUT}/{world.runs['disease']}/checkpoints/last.pt"
    scratch = package.parent / "weights.pt"
    write_checkpoint_without_model_spec(scratch, data_dir=world.workspace)
    restamp(package, path, scratch.read_bytes())


def _another_graph(package, world):
    path = f"runs/{LAYOUT}/{world.runs['disease']}/checkpoints/last.pt"

    def change(payload):
        payload["training_input_digests"]["node_features"] = "3" * 64
    restamp(package, path, _bump(package / path, change))


class _Unsafe:
    """A global the safe loader refuses."""


def _unsafe_global(package, world):
    import io

    import torch

    path = f"runs/{LAYOUT}/{world.runs['disease']}/checkpoints/last.pt"
    buffer = io.BytesIO()
    torch.save({"model_spec": _Unsafe()}, buffer)
    restamp(package, path, buffer.getvalue())


_BEFORE = ()   # no reader may run
_WS = ("read_split_manifest", "verify_workspace")
#: (case, how the package is made hostile, the words after "Not imported: ",
#: the readers that may run before the refusal)
HOSTILE = [
    ("a member that is a link", _link_member, "workspace/num_nodes.json is a link", _BEFORE),
    ("workspace/ a linked folder", _link_workspace, "not readable: workspace is a link",
     _BEFORE),
    ("a FIFO member", _fifo, "workspace/num_nodes.json is not a file", _BEFORE),
    ("a socket member", _socket, "workspace/num_nodes.json is not a file", _BEFORE),
    ("a file listed outside the allow-list (config.yaml)",
     _listed("runs/gatv2/r/config.yaml"), "it lists a file this version does not take", _BEFORE),
    ("a file listed outside the allow-list (evaluations.json)",
     _listed("runs/gatv2/r/checkpoints/evaluations.json"),
     "it lists a file this version does not take", _BEFORE),
    ("a file listed under workspace/runs", _listed("workspace/runs/x/config.yaml"),
     "it lists a file this version does not take", _BEFORE),
    ("a missing file", _missing, "the package is incomplete", _BEFORE),
    ("a half-copied file", _truncated, "the package is incomplete", _BEFORE),
    ("a wrong digest at the right size", _wrong_digest,
     "workspace/kg.json does not match the package: its checksum (SHA-256) differs", _BEFORE),
    ("a record over 1 MB", _raw(b" " * 1_000_001), "its record is larger than 1 MB", _BEFORE),
    ("a lone surrogate", _raw(b'{"format": "\\ud800"}'), "its record is not plain data",
     _BEFORE),
    ("NaN", _raw(b'{"format": NaN}'), "its record is not plain data", _BEFORE),
    ("a duplicate key", _raw(b'{"format": 1, "format": 2}'), "its record states a key twice",
     _BEFORE),
    ("deep nesting", _deep, "its record is not plain data", _BEFORE),
    ("an unknown key", _record(lambda r: r.update(extra=1)),
     "its record does not follow its format", _BEFORE),
    ("another format", _record(lambda r: r.update(format="shepherd-package/2")),
     "the package was made by a newer version of SHEPHERD", _BEFORE),
    ("..", _renamed("workspace/../kg.json"), "it lists a name a drive cannot hold", _BEFORE),
    ("an absolute path", _renamed("/etc/passwd"), "it lists a name a drive cannot hold",
     _BEFORE),
    ("a backslash", _renamed("workspace\\kg.json"), "it lists a name a drive cannot hold",
     _BEFORE),
    ("con.json", _renamed("workspace/con.json"), "it lists a name a drive cannot hold", _BEFORE),
    ("kg?.json", _renamed("workspace/kg?.json"), "it lists a name a drive cannot hold", _BEFORE),
    ("a trailing dot", _renamed("workspace/kg.json."), "it lists a name a drive cannot hold",
     _BEFORE),
    ("case twins", _twins, "it lists a name a drive cannot hold", _BEFORE),
    ("a fingerprint not the manifest's listed digest", _fingerprint,
     "its record contradicts itself", _BEFORE),
    ("a consistent record over a tampered split_manifest.json", _tampered_manifest,
     "the package's workspace does not pass its own checks", _WS),
    ("a weights-only checkpoint", _weights_only,
     "whose record this version cannot read", (*_WS, "read_gene_fixture",
                                                "read_workspace_build", "read_checkpoint",
                                                "read_model_record")),
    ("a checkpoint recording another graph", _another_graph, "node_features",
     (*_WS, "read_gene_fixture", "read_workspace_build", "read_checkpoint",
      "read_model_record")),
    ("a checkpoint holding a global the safe loader refuses", _unsafe_global,
     "which cannot be read as a checkpoint",
     (*_WS, "read_gene_fixture", "read_workspace_build", "read_checkpoint",
      "read_model_record")),
]


@pytest.mark.parametrize("case, make, words, readers", HOSTILE,
                         ids=[case for case, *_ in HOSTILE])
def test_a_hostile_package_is_refused_by_the_command_and_nothing_is_published(
        world, pkg, b, tmp_path, case, make, words, readers):
    from src.utils.job_progress import read_progress

    package = pkg()
    if make in (_weights_only, _another_graph, _unsafe_global):
        make(package, world)
    else:
        make(package)
    # The preview read this record (its digest, whatever its bytes are).
    request = _request(package, b)
    driver = tmp_path / "spy.py"
    driver.write_text(SPY.format(repo=str(REPO), script=str(SCRIPT)))
    spied, progress = tmp_path / "calls.json", tmp_path / f"{JOB}.progress.json"
    done = _run_command(_argv(request, progress), script=driver, SPY=str(spied))
    assert done.returncode == 1, (done.stdout[-1000:], done.stderr[-2000:])
    last = done.stderr.strip().splitlines()[-1]
    assert last.startswith("Not imported: ") and words in last, last
    called = json.loads(spied.read_text())
    assert {name for name, _file in called} <= set(readers), called
    if "read_checkpoint" in readers:
        # The refusal is the reader's own, after the workspace's readers passed.
        assert called[-1][0] in ("read_checkpoint", "read_model_record"), called
    assert read_progress(progress) is not None
    _untouched(b)


# ---------------------------------------------------------------------------
# A cancel, an orphaned child
# ---------------------------------------------------------------------------
#: The import command held before it copies the first member whose path holds
#: PKG_AT; with PKG_ORPHAN it then finds its service gone.
HELD = textwrap.dedent('''
    import os, runpy, sys, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    import src.evaluation.package_transfer as pt
    import src.utils.job_progress as jp
    import src.kg.acquire as acquire
    ready, go, at = (Path(os.environ["PKG_READY"]), Path(os.environ["PKG_GO"]),
                     os.environ["PKG_AT"])
    def hold(source):
        if at in str(source) and not ready.exists():
            ready.write_text("held")
            if os.environ.get("PKG_ORPHAN"):
                jp.os.getppid = lambda: 1
            else:
                while not go.exists():
                    time.sleep(0.05)
    real_copy, real_in = pt.copy_member, acquire._copy_in
    def copied(source, target, **kwargs):
        hold(source)
        return real_copy(source, target, **kwargs)
    def copied_in(item, staging, progress):
        hold(item.path)
        return real_in(item, staging, progress)
    pt.copy_member = copied
    acquire._copy_in = copied_in
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def _held(tmp_path, request, at, orphan=False):
    driver = tmp_path / "held.py"
    driver.write_text(HELD.format(repo=str(REPO), script=str(SCRIPT)))
    ready, go = tmp_path / "ready", tmp_path / "go"
    progress = tmp_path / f"{request.job_id}.progress.json"
    env = _env(PKG_READY=str(ready), PKG_GO=str(go), PKG_AT=at,
               **({"PKG_ORPHAN": "1"} if orphan else {}))
    child = subprocess.Popen([sys.executable, str(driver), *_argv(request, progress)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    deadline = time.monotonic() + 120
    while not ready.exists() and child.poll() is None:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return child


@pytest.mark.parametrize("at", ["workspace/kg.json", "checkpoints/last.pt", "sources/mondo"])
def test_a_cancel_in_each_stage_keeps_only_what_was_committed(world, pkg, b, tmp_path, at):
    package = pkg()
    child = _held(tmp_path, _request(package, b), at)
    child.send_signal(signal.SIGINT)
    _out, err = child.communicate(timeout=120)
    assert child.returncode == 130, err[-2000:]
    root, sources = b
    assert os.listdir(root) == []  # the new workspace's staging is gone too
    kept = sorted(os.listdir(sources))
    assert kept == [], kept  # the first source file was being copied: none committed


def test_a_cancel_after_some_source_files_are_kept_keeps_those_and_adds_nothing_else(
        world, pkg, b, tmp_path):
    package = pkg()
    child = _held(tmp_path, _request(package, b), "sources/phenotype.hpoa")
    child.send_signal(signal.SIGINT)
    _out, err = child.communicate(timeout=120)
    assert child.returncode == 130, err[-2000:]
    root, sources = b
    assert os.listdir(root) == []
    assert sorted(os.listdir(sources)) == ["hpo", "mondo"]


def test_an_orphaned_child_publishes_nothing(world, pkg, b, tmp_path):
    package = pkg()
    child = _held(tmp_path, _request(package, b), "checkpoints/last.pt", orphan=True)
    _out, err = child.communicate(timeout=120)
    assert child.returncode == 130, err[-2000:]
    assert "Stopped:" in err
    _untouched(b)


#: Where a reused workspace's commit is orphaned: at its last parent check,
#: or just after its Nth publish (the fixture, the base run, the child run,
#: the import record).
ORPHANED_AT = ["the last check", "the fixture", "the first run", "the last run",
               "the import record"]


@pytest.mark.parametrize("at", range(len(ORPHANED_AT)), ids=ORPHANED_AT)
def test_a_reuse_commit_orphaned_part_way_finishes_and_ends_published(
        world, pkg, b, tmp_path, monkeypatch, sigint_kept, at):
    """P3-R1 (C.5, §2.7): a reused workspace's commit is one unit. Orphaned
    at its last parent check, it adds nothing; orphaned after any of its
    publishes, the fixture, every run and the import record are published
    all the same, and the job ends at the stage ``published`` with each
    item said, a child past it reading complete."""
    import src.evaluation.package_transfer as pt
    import src.utils.job_progress as jp
    from src.kg.package_format import read_import_records
    from src.utils.job_progress import OWNER_ENV, PUBLISHED, JobOrphaned, JobProgress

    job = "package_import-20261201-000000-f5f5f5"
    _import(pkg("workspace"), b)
    root, _sources = b
    ws = root / "fixture"
    shutil.rmtree(ws / "derived")
    before = tree(ws)
    monkeypatch.delenv(OWNER_ENV, raising=False)
    path = tmp_path / f"{job}.progress.json"
    progress = JobProgress(path)
    parent = os.getppid()

    def orphaned() -> None:
        monkeypatch.setattr(jp.os, "getppid", lambda: parent + 1)

    published = []

    def counted(real):
        def publish(*args, **kwargs):
            done = real(*args, **kwargs)
            published.append(str(args[0]))
            if len(published) == at:
                orphaned()
            return done
        return publish

    real_hold = pt.hold_cancel

    def held(given):
        release = real_hold(given)
        if at == 0:
            orphaned()
        return release

    monkeypatch.setattr(pt, "hold_cancel", held)
    monkeypatch.setattr(pt, "publish_directory", counted(pt.publish_directory))
    monkeypatch.setattr(pt, "publish_bytes", counted(pt.publish_bytes))
    request = {"progress": progress, "name": None, "into": "fixture", "sources_dir": None,
               "job_id": job}
    if at == 0:
        with pytest.raises(JobOrphaned):
            _import(pkg(), b, **request)
        assert tree(ws) == before and published == []
        assert jp.read_progress(path)["stage"] != PUBLISHED
        return
    result = _import(pkg(), b, **request)
    assert len(published) == 4, published
    assert result.fixture == "added"
    assert {state for _l, _n, state in result.runs} == {"added"}
    for task in ("base", "disease"):
        assert (ws / "runs" / LAYOUT / world.runs[task] / "checkpoints" / "last.pt").is_file()
    (imported,) = [r for r in read_import_records(ws) if r["job_id"] == job]
    assert imported["fixture"] == "added"
    assert {r["state"] for r in imported["runs"]} == {"added"} and len(imported["runs"]) == 2
    written = jp.read_progress(path)
    assert written["stage"] == PUBLISHED
    assert {key: item["level"] for key, item in written["items"].items()
            if key in ("workspace", "fixture") or key.startswith("run:")} == {
        "workspace": "already_here", "fixture": "added",
        **{f"run:{LAYOUT}/{world.runs[task]}": "added" for task in ("base", "disease")}}
    assert not (ws / ".incoming").exists()


# ---------------------------------------------------------------------------
# The command's words and exits
# ---------------------------------------------------------------------------
def test_the_command_says_what_it_added_and_refuses_a_name_taken(pkg, b):
    package = pkg()
    done = _run_command(_argv(_request(package, b)))
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Imported into a new workspace, fixture: 2 model run(s) added" in done.stdout
    again = _run_command(_argv(_request(package, b)))
    assert again.returncode == 1
    assert again.stderr.strip().splitlines()[-1] == (
        "Not imported: a workspace named fixture is here already. Nothing was replaced.")
    usage = _run_command(_argv(replace(_request(package, b), manifest_sha256="x")))
    assert usage.returncode == 2 and "is not a SHA-256" in usage.stderr


# ---------------------------------------------------------------------------
# §0's pass conditions, through the runner: an export, then an import into a
# fresh root, each the real script started by `TrainingManager.start_data_job`
# with its records and progress files
# ---------------------------------------------------------------------------
ENDED = ("completed", "failed", "cancelled", "interrupted")


def _ran(manager, kind, args, inputs, owned):
    job_id = manager.new_job_id(kind)
    owned = [Path(str(path).format(job_id=job_id)) for path in owned]
    started = manager.start_data_job(kind, job_id=job_id, args=args, inputs=inputs,
                                     owned_paths=owned)
    assert started["success"], started
    deadline = time.monotonic() + 300
    while True:
        status = manager.job_status(job_id)
        if status["status"] in ENDED:
            break
        assert time.monotonic() < deadline, status
        time.sleep(0.2)
    assert status["status"] == "completed", (status, manager.get_log(kind)["lines"][-30:])
    assert status["progress"]["stage"] == "published" and status["after_publish"]
    assert not any(path.exists() for path in owned), owned
    return status


def _digests(directory: Path, pattern: str):
    return {path.relative_to(directory).as_posix(): sha(path)
            for path in sorted(directory.glob(pattern))}


def _round_trip(tmp_path, a_workspace: Path, runs, model, *, a_sources=None, digests=None):
    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    manager.open_records(tmp_path / "records")
    drive = tmp_path / "drive"
    drive.mkdir()
    device = os.stat(drive).st_dev
    fingerprint = sha(a_workspace / "split_manifest.json")
    args = ["--transfer-dir", str(drive), "--device", str(device), "--name", "demo-20261201",
            "--contents", "model", "--workspace-dir", str(a_workspace),
            "--workspace-name", a_workspace.name, "--fingerprint", fingerprint]
    for run in runs:
        args += ["--run", f"{LAYOUT}/{run}"]
    args += ["--model", f"{LAYOUT}/{model}/last.pt="
             f"{sha(a_workspace / 'runs' / LAYOUT / model / 'checkpoints' / 'last.pt')}"]
    if a_sources is not None:
        args += ["--sources-dir", str(a_sources)]
        args += [arg for role, digest in digests.items()
                 for arg in ("--source", f"{role}={digest}")]
    _ran(manager, "package_export", args,
         {"workspace": a_workspace.name, "package": "demo-20261201", "contents": "model",
          "model": None, "runs": list(runs), "include_sources": a_sources is not None,
          "sources": dict(digests or {}), "transfer_dir": str(drive), "device": device},
         [drive / ".incoming" / "{job_id}"])
    package = drive / "demo-20261201"
    assert sorted(os.listdir(drive)) == ["demo-20261201"]

    root, sources = tmp_path / "b" / "workspaces", tmp_path / "b" / "sources"
    root.mkdir(parents=True)
    sources.mkdir()
    _ran(manager, "package_import",
         ["--package-dir", str(package), "--manifest-sha256", record_sha(package),
          "--device", str(device), "--workspaces-root", str(root), "--name", "demo",
          "--sources-dir", str(sources)],
         {"package": "demo-20261201", "manifest_sha256": record_sha(package),
          "workspaces_root": str(root), "sources_dir": str(sources),
          "workspace": {"action": "new", "name": "demo"}, "runs": list(runs), "sources": []},
         [root / ".build-{job_id}", sources / ".incoming" / "{job_id}"])
    b_workspace = root / "demo"
    # 1. The dataset fingerprint, byte for byte.
    assert sha(b_workspace / "split_manifest.json") == fingerprint
    # 2. Every checkpoint's SHA-256 under the same run directory name.
    for run in runs:
        assert _digests(b_workspace, f"runs/{LAYOUT}/{run}/checkpoints/*.pt") == \
            _digests(a_workspace, f"runs/{LAYOUT}/{run}/checkpoints/*.pt")
    assert _digests(b_workspace, "runs/*/*/checkpoints/*.pt")
    assert sorted(p.name for p in (b_workspace / "runs" / LAYOUT).iterdir()) == sorted(runs)
    return b_workspace, sources


def test_a_demo_workspace_and_its_fine_tuned_model_move_through_the_runner(tmp_path):
    """The demo workspace (`registered_cohort.write_demo_workspace`) with a
    base and a disease child (`trained_children`): a synthetic dataset names
    no source files, so the package carries none."""
    from src.evaluation.workspace_check import verify_workspace
    from tests.fixtures.registered_cohort import write_demo_workspace
    from tests.fixtures.trained_children import BASE_RUN, CHILD_RUNS, train_children

    a_workspace = write_demo_workspace(tmp_path / "a" / "demo")
    train_children(a_workspace, tasks=("disease",))
    b_workspace, sources = _round_trip(tmp_path, a_workspace, (BASE_RUN, CHILD_RUNS["disease"]),
                                       CHILD_RUNS["disease"])
    verify_workspace(b_workspace)
    assert os.listdir(sources) == []


def test_a_built_workspace_its_models_and_its_source_files_move_through_the_runner(world,
                                                                                    tmp_path):
    """A workspace built from source files, with them: each source digest
    is kept on B byte for byte, by B's own receipt."""
    from src.kg import source_store

    b_workspace, sources = _round_trip(
        tmp_path, world.workspace, (world.runs["base"], world.runs["disease"]),
        world.runs["disease"], a_sources=world.sources, digests=world.digests)
    # 3. Every source digest, byte for byte.
    for role, digest in world.digests.items():
        a_file = source_store.resolve(world.sources, role, digest)
        b_file = source_store.resolve(sources, role, digest)
        assert sha(b_file) == sha(a_file) == digest
    assert ".incoming" not in os.listdir(sources)
    assert not [n for n in os.listdir(b_workspace.parent) if n.startswith(".")]
