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

**Lane Q3 (SPEC I.3, I.8, 2026-12-02).** Server A keeps a results registry
with the disease child measured on a data version and registered
(`build_world(measured=True)`), and writes two more packages: the child with
its test results (``results``), and the child alone with its base as lineage
(``child``). Decision 6: a member whose bytes are not the listed ones fails
the import before anything is copied, whether the import would add it or
not; a source its dataset record does not name and a reused workspace's
file its split manifest does not bind fail at ``workspace``; a source whose
received bytes differ fails at its acquisition, no later source acquired,
saying what was kept; a checkpoint's record words other than its bytes, and a
lineage its child's bytes do not name, fail at ``models``; test results are
checked by the registry's own readers whether added or not, not added (▲)
without a usable registry or one that holds other data under their label, and
a result that fails its check fails the whole import, leaving no
``<registry>/.incoming``; a result whose model is not added is not added, and
a commit that fails after ``published`` leaves them not added, exit 0.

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
    LABEL,
    LAYOUT,
    build_world,
    drop,
    export,
    lineage_of,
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
    derives the workspace's gene fixture), and a results registry with the
    disease child measured and registered."""
    return build_world(tmp_path_factory.mktemp("server-a"), tasks=("disease", "gene"),
                       fixture=False, measured=True)


@pytest.fixture(scope="module")
def made(world, tmp_path_factory):
    """A's packages, each written once by the real export: the disease child
    with its sources (``model``), the gene child without (``gene``), the
    workspace alone (``workspace``), the disease child with its sources and
    its test results (``results``), and the disease child alone, its base left
    out as lineage (``child``)."""
    from src.kg.package_format import read_manifest

    drive = tmp_path_factory.mktemp("drive")
    made = {
        "model": export(world, drive, name="model", task="disease"),
        "gene": export(world, drive, name="gene", task="gene", sources=False,
                       job_id="package_export-20261201-000000-e1e1e1"),
        "workspace": export(world, drive, name="workspace", task=None, sources=False,
                            job_id="package_export-20261201-000000-e2e2e2"),
        "results": export(world, drive, name="results", task="disease", results=True,
                          job_id="package_export-20261201-000000-e3e3e3"),
    }
    made["child"] = export(world, drive, name="child", task="disease", sources=False,
                           runs=((LAYOUT, world.runs["disease"]),),
                           lineage=lineage_of(read_manifest(made["model"])),
                           job_id="package_export-20261201-000000-e4e4e4")
    return made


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


@pytest.fixture
def reg(tmp_path, monkeypatch):
    """Server B's results registry, empty, and the deployment's
    (``SHEPHERD_REGISTRY``), so a registration's own check takes it."""
    from src.config.server_settings import ENV_REGISTRY

    folder = tmp_path / "b" / "registry"
    folder.mkdir(parents=True)
    monkeypatch.setenv(ENV_REGISTRY, str(folder))
    return folder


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
        self.stages, self.items, self.said = [], {}, {}

    def stage(self, name, **_kwargs):
        self.stages.append(name)

    def advance(self, *_args, **_kwargs):
        pass

    def item(self, key, level, **kwargs):
        self.items[key] = level
        self.said[key] = kwargs

    def check_parent(self):
        pass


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


#: The import command with this server's source reader refusing the HPO file
#: (a reader of this revision stricter than the exporter's): decision 4's case.
STRICTER = textwrap.dedent('''
    import runpy, sys
    sys.path.insert(0, {repo!r})
    import src.kg.acquire as acquire
    from src.kg.source_store import SourceRefused
    real = acquire.verify_source
    def stricter(role, path):
        if role == "hpo":
            raise SourceRefused("this server's reader refuses it.", level_reached="received")
        return real(role, path)
    acquire.verify_source = stricter
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def test_a_source_file_its_reader_refuses_is_not_kept_and_the_import_goes_on(pkg, b,
                                                                            tmp_path):
    """Decision 4 kept (I.8): an intact source file (its bytes the record's and
    the one its dataset record names) that this server's reader refuses is not
    kept, and the workspace and its models are added (exit 0). *Until lane Q3
    this test restamped hp.obo with annotation rows; that is now I.3.2's
    source its dataset record does not name, which fails the import
    (`test_a_source_its_dataset_record_does_not_name_fails_before_anything_is_acquired`).*"""
    package = pkg()
    driver = tmp_path / "stricter.py"
    driver.write_text(STRICTER.format(repo=str(REPO), script=str(SCRIPT)))
    done = _run_command(_argv(_request(package, b)), script=driver)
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


@pytest.mark.parametrize("stage", ["receipt", "listing", "check", "digest_check"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"])
def test_a_kept_source_whose_read_the_system_refuses_is_not_added_in_the_store_s_words(
        world, pkg, b, monkeypatch, caplog, stage, errno_name):
    """**N3 fix round 4, P4-5** (BACKLOG 122; the probe of wt/n3's head 893de11f,
    2026-12-20): the import job's own reads of the store (`_sources_to_add`,
    `_import_sources`) took every refusal of `source_store.resolve` for a file not kept,
    one whose read the system refused (`READ_REFUSED`) included, and acquired it. With the
    HPO role folder unsearchable (its digest folder's check refused), the acquisition's write
    then failed and the job said "HPO: not kept. The file could not be kept (Permission
    denied).": the system's text, at the wrong stage, and "not kept" for a kept file, while
    its preview said the check's refusal. Now such a source is not acquired: it is not added,
    in the store's words (its stage, the class, the administrator's step), as the preview
    says it, its progress item keeps that refusal as its cause, the job's line says "HPO: not
    added." with those words, the import goes on, nothing is written for it, each refused
    read is logged once, and the next import, the fault gone, finds it kept."""
    import importlib.util
    import logging

    from src.config import system_refusals
    from src.kg import source_store
    from src.kg.acquire import NOT_RECEIVED
    from src.kg.package_format import read_import_records
    from tests.fixtures.refused_reads import CLASSES

    root, sources = b
    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    package = pkg()
    digest = world.digests["hpo"]
    directory = sources / "hpo" / digest
    [receipt] = directory.glob("receipt-*.json")
    [kept] = [p for p in directory.iterdir() if not p.name.startswith("receipt-")]
    before = sorted(str(path.relative_to(sources)) for path in sources.rglob("*"))
    marker = f"N3_FIX4_IMPORT_{stage}_{errno_name}"
    code = getattr(errno, errno_name)
    armed, refused = {"on": True}, []
    under = str(sources / "hpo") + os.sep
    real_open, real_iterdir, real_lstat = Path.open, Path.iterdir, Path.lstat
    real_stat, real_mkdir = os.stat, os.mkdir

    def refuse(path):
        refused.append(path)
        raise OSError(code, marker, os.fsdecode(path))

    def opened(path, *args, **kwargs):
        if armed["on"] and stage == "receipt" and path == receipt:
            refuse(path)
        return real_open(path, *args, **kwargs)

    def listed(path):
        if armed["on"] and stage == "listing" and path == directory:
            refuse(path)
        return real_iterdir(path)

    def checked(path):
        if armed["on"] and stage == "check" and path == kept:
            refuse(path)
        return real_lstat(path)

    def in_role(path):
        # The role folder without its search (x) bit, as the service account meets it:
        # nothing under it can be checked or made.
        return (armed["on"] and stage == "digest_check" and isinstance(path, (str, bytes, os.PathLike))
                and os.fsdecode(path).startswith(under))

    def stated(path, *args, **kwargs):
        if in_role(path):
            refuse(path)
        return real_stat(path, *args, **kwargs)

    def made(path, *args, **kwargs):
        if in_role(path):
            refuse(path)
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(os, "stat", stated)
    monkeypatch.setattr(os, "mkdir", made)
    refused_class = CLASSES[errno_name]
    verb = {"receipt": "read", "listing": "list", "check": "check", "digest_check": "check"}[stage]
    said = f"({system_refusals.words(refused_class, verb)}); {system_refusals.next_step(refused_class)}"
    # K01 part 2, fix round 5 (the fifth probe's F4, 2026-12-21): the digest folder by its file.
    folder = f"the directory for the hpo file {digest[:12]}"
    words = {"receipt": f"the receipt {receipt.name} cannot be read {said}",
             "listing": f"{folder} cannot be listed {said}",
             "check": f"{kept.name} cannot be checked {said}",
             "digest_check": f"{folder} cannot be checked {said}"}[stage]
    progress = _Said()
    with caplog.at_level(logging.WARNING):
        result = _import(package, b, progress=progress)
    states = {role: (state, why) for role, state, why in result.sources}
    assert states["hpo"] == ("not_added", words), states["hpo"]
    assert {role: state for role, (state, _why) in states.items() if role != "hpo"} == \
        dict.fromkeys(("mondo", "phenotype_hpoa", "genes_to_phenotype"), "already_kept")
    assert result.created and {state for _l, _n, state in result.runs} == {"added"}
    assert progress.items["hpo"] == NOT_RECEIVED
    assert progress.said["hpo"] == {"reason": words, "sha256": digest,
                                    "cause": source_store.READ_REFUSED[refused_class]}
    spec = importlib.util.spec_from_file_location("import_package_cli", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    lines = cli._said(result)
    assert f"HPO: not added. {words}" in lines, lines
    assert not [line for line in lines if "not kept" in line], lines
    shown = json.dumps([states, lines, progress.said])
    assert [text for text in (marker, "Errno", "OSError") if text in shown] == []
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert refused and len(logged) == len(refused), "each refused read is logged once"
    (record,) = read_import_records(root / "fixture")
    assert {s["role"]: s["state"] for s in record["sources"]}["hpo"] == "not_kept"

    armed["on"] = False
    assert sorted(str(path.relative_to(sources)) for path in sources.rglob("*")) == before, \
        "nothing was written in the source files folder"
    again = _import(package, b, name=None, into="fixture", job_id=JOB.replace("f0f0f0", "f1f1f1"))
    assert {role: state for role, state, _why in again.sources}["hpo"] == "already_kept"


@pytest.mark.parametrize("pair", [("EIO", "EACCES"), ("EMFILE", "EACCES"), ("EIO", "EIO")],
                         ids="+".join)
def test_a_kept_source_with_two_receipts_refused_by_two_classes_says_each_step_once(
        world, pkg, b, monkeypatch, caplog, pair):
    """**N3 fix round 7, P7-1** (BACKLOG 122; probe 7 of wt/n3's head 89c0f6fe, 2026-12-21):
    the kept HPO file has two receipts whose reads the system refuses by two classes. The
    store joined its facts and their steps with "; ", so the import's result row, its
    progress item (which the job's status returns), its last words and its preview said
    "…then try again.; Ask the administrator …". Now the store's words say the facts, then
    each distinct step once, its own sentence (`system_refusals.said_together`): the row,
    the item, the last words ("HPO: not added. <words>") and the end card's ✕ line carry no
    ".;" and each step once; the item's cause stays the first read's class; each read is
    logged once; the next import, the fault gone, finds it kept."""
    import importlib.util
    import logging

    from src.config import system_refusals
    from src.kg import source_store
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    root, sources = b
    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    package = pkg()
    digest = world.digests["hpo"]
    directory = sources / "hpo" / digest
    [first] = directory.glob("receipt-*.json")
    second = first.with_name(first.name.replace("receipt-2", "receipt-3", 1))
    assert second != first
    shutil.copyfile(first, second)
    marker = "N3_FIX7_IMPORT_" + "_".join(pair)
    faults = {first: getattr(errno, pair[0]), second: getattr(errno, pair[1])}
    armed, refused = {"on": True}, []
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if armed["on"] and path in faults:
            refused.append(path)
            raise OSError(faults[path], marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    classes = [CLASSES[name] for name in pair]
    steps = list(dict.fromkeys(system_refusals.next_step(refused) for refused in classes))
    words = "; ".join(f"the receipt {receipt.name} cannot be read "
                      f"({system_refusals.words(refused, 'read')})"
                      for receipt, refused in zip((first, second), classes, strict=True)) + \
        "; " + " ".join(steps)
    progress = _Said()
    with caplog.at_level(logging.WARNING):
        result = _import(package, b, progress=progress)
    states = {role: (state, why) for role, state, why in result.sources}
    assert states["hpo"] == ("not_added", words), states["hpo"]
    assert progress.said["hpo"] == {"reason": words, "sha256": digest,
                                    "cause": source_store.READ_REFUSED[classes[0]]}
    spec = importlib.util.spec_from_file_location("import_package_cli", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    lines = cli._said(result)
    assert f"HPO: not added. {words}" in lines, lines
    job = {"job_id": JOB, "kind": "package_import", "status": "completed",
           "started": "2026-12-21T07:40:00Z", "ended": "2026-12-21T07:45:00Z",
           "error_message": None, "after_publish": True,
           "inputs": {"package": package.name, "transfer_dir": str(package.parent),
                      "sources_dir": str(sources), "workspaces_root": str(root),
                      "workspace": {"action": "new", "name": "fixture"}},
           "progress": {"stage": "published", "items": {
               key: {"level": level, **progress.said[key]}
               for key, level in progress.items.items()}}}
    card = _plain(pp.import_done_html(pp._with_roots(job)))
    shown = json.dumps([states, lines, progress.said]) + card
    assert ".;" not in shown and "again.." not in shown, shown
    assert [card.count(step) for step in steps] == [1] * len(steps), card
    assert [text for text in (marker, "Errno", "OSError") if text in shown] == []
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert refused and len(logged) == len(refused), "each refused read logged once"

    armed["on"] = False
    again = _import(package, b, name=None, into="fixture", job_id=JOB.replace("f0f0f0", "f1f1f1"))
    assert {role: state for role, state, _why in again.sources}["hpo"] == "already_kept"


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


def test_f9_a_transfer_folder_mounted_at_the_workspaces_runs_takes_no_import(world, pkg, b,
                                                                              tmp_path,
                                                                              monkeypatch):
    """Fix round 2 of the write rule, F9: an import into a workspace here checked the
    workspace, then wrote its staging, the fixture and each run below it, so a
    transfer folder mounted whole at ``<ws>/runs`` took a layout folder before the
    rename failed (training refuses the same place). Each place written is compared
    before the staging is made: refused with ``kept_apart``, the workspace unchanged."""
    from src.config import server_settings
    from tests.unit.test_write_rule import _SecondPath

    _import(pkg("workspace"), b)
    root, _sources = b
    ws = (root / "fixture").resolve()
    transfer = tmp_path / "T"
    transfer.mkdir()
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    monkeypatch.setattr(server_settings, "os", _SecondPath({ws / "runs": transfer.resolve()}))
    before = tree(ws)
    error = _refused(pkg("gene"), b, "kept_apart", "The run ",
                     f"lies inside, by another path, the transfer folder {transfer.resolve()}",
                     name=None, into="fixture", job_id="package_import-20261201-000000-f1f1f1")
    assert error.stage == "workspace"
    assert tree(ws) == before and os.listdir(transfer) == []


def test_f9_a_transfer_folder_mounted_at_a_role_folder_takes_no_source_file(pkg, b, tmp_path,
                                                                             monkeypatch):
    """Fix round 2 of the write rule, F9, at an import's source files: the source
    store was checked at its root, so a transfer folder mounted whole at
    ``<sources>/hpo`` took the file's claim and its folder. The staging and each
    role's folder it adds are compared before the first file is acquired: refused
    with ``kept_apart``, no workspace and no source file added."""
    from src.config import server_settings
    from tests.unit.test_write_rule import _SecondPath

    root, sources = b
    transfer = tmp_path / "T"
    transfer.mkdir()
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    monkeypatch.setattr(server_settings, "os",
                        _SecondPath({sources.resolve() / "hpo": transfer.resolve()}))
    error = _refused(pkg("model"), b, "kept_apart", "The hpo files' folder ",
                     f"is, by another path, the transfer folder {transfer.resolve()}")
    assert error.stage == "checking"
    _untouched(b)
    assert os.listdir(transfer) == []


@pytest.mark.parametrize("into", [None, "fixture"])
def test_f13_the_source_places_are_compared_before_the_workspace_is_staged(pkg, b, tmp_path,
                                                                           monkeypatch, into):
    """Probe 3 of the write rule, F13: an import run by hand compared the source
    places only in step 5, so a new workspace was copied whole into its staging, and
    an import into a workspace here made ``<ws>/.incoming/<job>``, before the
    refusal removed them again. The source places are compared before either
    workspace step starts, as the service compares them at its start."""
    from src.config import server_settings
    from src.evaluation import package_transfer
    from tests.unit.test_write_rule import _SecondPath

    root, sources = b
    transfer = tmp_path / "T"
    transfer.mkdir()
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    monkeypatch.setattr(server_settings, "os",
                        _SecondPath({sources.resolve() / "hpo": transfer.resolve()}))
    for step in ("_new_workspace", "_reused_workspace"):
        monkeypatch.setattr(package_transfer, step,
                            lambda *a, **k: pytest.fail("the workspace step started first"))
    changes = {} if into is None else {"name": None, "into": into}
    error = _refused(pkg("model"), b, "kept_apart", "The hpo files' folder ",
                     f"is, by another path, the transfer folder {transfer.resolve()}", **changes)
    assert error.stage == "checking"
    _untouched(b)
    assert os.listdir(transfer) == []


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
        world, pkg, b, here):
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


#: A loader's text holding what no reader may see: a device, a host and port, markup, a path.
LEAKY = ("cannot use device cuda:0 at 10.0.0.7:8264 <img src=x onerror=alert(1)> "
         "/srv/models/gb10/best.pt")


@pytest.mark.parametrize("raised", ["two lines", "one line", "changed", "outside"])
def test_a_checkpoint_read_refused_says_no_loader_text_and_no_server_path(
        world, pkg, b, monkeypatch, caplog, tmp_path, raised):
    """**A refused checkpoint read says the run, the file and what happened, never the loader's
    text nor a server path** (the owner's supplement, LR-S 三, 2026-12-07; the integration
    recheck's R-INT1-1): the loader's refusal, on two lines or one, holding a device, a host and
    port, markup and a path, is said by its kind (``Ref: <its kind>``,
    `checkpoint_paths.refusal_line`), its whole text in the service log; the reader's own
    refusals, whose text names server paths (`CheckpointChanged`, `ReadOutside`), are worded
    from their facts. The words are what the package page's "Not imported: " lead and Why row
    draw. Fails on 7c732fe, whose words carried the exception's text (`_read_model`)."""
    import logging
    import pickle

    import src.evaluation.package_transfer as pt
    from src.utils.checkpoint_io import CheckpointChanged
    from src.utils.fingerprint import ReadOutside

    def unreadable(path, **_kwargs):
        if raised == "changed":
            raise CheckpointChanged(path, "a" * 64, "b" * 64)
        if raised == "outside":
            raise ReadOutside(path, Path(path).parent, Path("/srv/models/gb10/best.pt"))
        raise error

    error = (RuntimeError(f"{LEAKY}\nretry via 10.0.0.8:8265") if raised == "two lines"
             else pickle.UnpicklingError(LEAKY))
    expected = {"changed": ", which is not the file the package lists: it holds "
                           "bbbbbbbbbbbb..., not aaaaaaaaaaaa...",
                "outside": ", which was opened outside the workspace, so it is not read"}.get(
        raised, f": the file cannot be read as a checkpoint; Ref: {type(error).__name__}.")
    monkeypatch.setattr(pt, "read_checkpoint", unreadable)
    with caplog.at_level(logging.WARNING):
        refused = _refused(pkg(), b, "run", expected)
    assert refused.words.startswith("the run ") and refused.stage == "models", refused.words
    for leak in ("cuda:0", "10.0.0.7", "10.0.0.8", "8264", "onerror", "<img", "/srv/models",
                 "gb10", str(tmp_path)):
        assert leak not in refused.words, (leak, refused.words)
    if raised in ("two lines", "one line"):
        assert str(error) in caplog.text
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
    # Decision 6 (I.3.2): every member is hashed before anything is copied, so
    # no checkpoint of the package is read, not even the base's before it.
    assert read == [] and loads == [], (read, loads)
    _untouched(b)


def test_every_checkpoint_read_is_weights_only_and_bound_to_its_digest(world, pkg, b,
                                                                       monkeypatch):
    import torch

    import src.evaluation.package_transfer as pt

    loads, read = [], []
    real_load, real_read = torch.load, pt.read_checkpoint
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(k) or real_load(*a, **k))
    monkeypatch.setattr(pt, "read_checkpoint",
                        lambda p, **k: read.append((str(p), k)) or real_read(p, **k))
    _import(pkg(), b)
    assert {Path(p).parent.parent.name for p, _k in read} == {
        world.runs["base"], world.runs["disease"]}
    assert all(k["weights_only"] is True and k["expected_sha256"] for _p, k in read), read
    assert loads and all(call.get("weights_only") is True for call in loads), loads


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
    if request.registry is not None:
        args += ["--registry", str(request.registry)]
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
     ": the file cannot be read as a checkpoint; Ref: UnpicklingError",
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
        world, pkg, b, tmp_path, monkeypatch, at):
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
                                     owned_paths=owned, folders={})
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


def _round_trip(tmp_path, a_workspace: Path, runs, model, *, a_sources=None, digests=None,
                a_registry=None, b_registry=None):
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
    if a_registry is not None:
        args += ["--results", "--registry", str(a_registry)]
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
    args = ["--package-dir", str(package), "--manifest-sha256", record_sha(package),
            "--device", str(device), "--workspaces-root", str(root), "--name", "demo",
            "--sources-dir", str(sources)]
    owned = [root / ".build-{job_id}", sources / ".incoming" / "{job_id}"]
    if b_registry is not None:
        args += ["--registry", str(b_registry)]
        owned.append(b_registry / ".incoming" / "{job_id}")
    status = _ran(manager, "package_import", args,
                  {"package": "demo-20261201", "manifest_sha256": record_sha(package),
                   "workspaces_root": str(root), "sources_dir": str(sources),
                   "workspace": {"action": "new", "name": "demo"}, "runs": list(runs),
                   "sources": []}, owned)
    b_workspace = root / "demo"
    # 1. The dataset fingerprint, byte for byte.
    assert sha(b_workspace / "split_manifest.json") == fingerprint
    # 2. Every checkpoint's SHA-256 under the same run directory name.
    for run in runs:
        assert _digests(b_workspace, f"runs/{LAYOUT}/{run}/checkpoints/*.pt") == \
            _digests(a_workspace, f"runs/{LAYOUT}/{run}/checkpoints/*.pt")
    assert _digests(b_workspace, "runs/*/*/checkpoints/*.pt")
    assert sorted(p.name for p in (b_workspace / "runs" / LAYOUT).iterdir()) == sorted(runs)
    if b_registry is not None:
        return b_workspace, sources, status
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


# ---------------------------------------------------------------------------
# Decision 6 (SPEC I.3.2): every listed member read and hashed once, before
# anything is copied, acquired or published, whether this import adds it or not
# ---------------------------------------------------------------------------
def _flip(package: Path, path: str) -> None:
    """One byte of the member `path` changed, at its listed size: only its
    digest tells the two apart."""
    target = package / path
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 1
    target.unlink()
    target.write_bytes(bytes(data))


def _copy(made, drive: Path, kind: str, name: str) -> Path:
    """`made[kind]` copied onto this test's drive as the package `name`."""
    return Path(shutil.copytree(made[kind], drive / name, symlinks=True))


def _state(*folders: Path):
    return [tree(folder) if folder.exists() else None for folder in folders]


def _member_of(package: Path, prefix: str, suffix: str = "") -> str:
    return next(entry["path"] for entry in record_of(package)["files"]
                if entry["path"].startswith(prefix) and entry["path"].endswith(suffix))


def _base(world) -> str:
    return f"runs/{LAYOUT}/{world.runs['base']}/"


#: (case, the package, the member changed, B made ready first (a package to
#: import before), how the import is asked). Each member is one this import
#: would not copy, or would copy only later, so the pass alone refuses it.
CHANGED = [
    ("a source to add", "model", lambda w: "sources/hp.obo", None, {}),
    ("a source already kept", "model", lambda w: "sources/hp.obo", "model",
     {"name": "second"}),
    ("a source with no folder set", "model", lambda w: "sources/hp.obo", None,
     {"sources_dir": None}),
    ("workspace/kg.json into an existing workspace", "gene", lambda w: "workspace/kg.json",
     "workspace", {"name": None, "into": "fixture"}),
    ("a checkpoint of a run already here", "model",
     lambda w: f"{_base(w)}checkpoints/last.pt", "model", {"name": None, "into": "fixture"}),
    ("a log of a run already here", "model", lambda w: ("log", f"{_base(w)}logs/"), "model",
     {"name": None, "into": "fixture"}),
    ("a fixture file when one is here", "gene",
     lambda w: "workspace/derived/gene_fixture/train_samples.json", "workspace",
     {"name": None, "into": "fixture"}),
    ("a results member with a registry", "results",
     lambda w: ("result", f"results/{LABEL}/", "ranks.json"), None, {"registry": "reg"}),
    ("a results member without one (none set, or the import box unticked)", "results",
     lambda w: ("result", f"results/{LABEL}/", "ranks.json"), None, {}),
]


@pytest.mark.parametrize("case, kind, member, before, changes", CHANGED,
                         ids=[case for case, *_ in CHANGED])
def test_a_member_whose_bytes_are_not_listed_fails_the_import_before_anything_is_added(
        world, made, drive, b, reg, case, kind, member, before, changes):
    """I.3.2, I.8: a wrong digest at the right size, for each member an import
    would not copy (or not yet), fails at ``reading``, naming the path and the
    check; B's workspaces, source files folder and registry are unchanged."""
    if before is not None:
        _import(_copy(made, drive, before, "first"), b,
                job_id="package_import-20261201-000000-f6f6f6")
    package = _copy(made, drive, kind, "changed")
    path = member(world)
    if isinstance(path, tuple):
        path = _member_of(package, *path[1:])
    _flip(package, path)
    root, sources = b
    was = _state(root, sources, reg)
    changes = {key: reg if value == "reg" else value for key, value in changes.items()}
    error = _refused(package, b, "differs",
                     f"{path} does not match the package: its checksum (SHA-256) differs.",
                     **changes)
    assert error.stage == "reading"
    assert _state(root, sources, reg) == was


def test_a_changed_member_through_the_command_exits_1_and_says_so(world, made, drive, b, reg,
                                                                tmp_path):
    package = _copy(made, drive, "results", "changed")
    path = _member_of(package, f"results/{LABEL}/", "report.json")
    _flip(package, path)
    done = _run_command(_argv(_request(package, b, registry=reg), tmp_path / "p.json"))
    assert done.returncode == 1, done.stdout[-2000:]
    assert done.stderr.strip().splitlines()[-1] == (
        f"Not imported: {path} does not match the package: its checksum (SHA-256) differs.")
    _untouched(b)
    assert list(reg.iterdir()) == []


# ---------------------------------------------------------------------------
# The two fingerprint checks (I.3.2, S2 and S5), at ``workspace``
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("existing", [False, True], ids=["new workspace", "existing workspace"])
def test_a_source_its_dataset_record_does_not_name_fails_before_anything_is_acquired(
        made, drive, b, existing):
    """An intact ``sources/hp.obo`` (restamped: its bytes are the listed ones)
    that is not the source the workspace's dataset record names fails into a
    new and an existing workspace alike, before any source is acquired."""
    changes = {}
    if existing:
        _import(_copy(made, drive, "workspace", "first"), b)
        changes = {"name": None, "into": "fixture",
                   "job_id": "package_import-20261201-000000-f7f7f7"}
    package = _copy(made, drive, "model", "unnamed")
    restamp(package, "sources/hp.obo", (package / "sources" / "phenotype.hpoa").read_bytes())
    root, sources = b
    was = _state(root, sources)
    error = _refused(package, b, "differs",
                     "sources/hp.obo is not the source its workspace's dataset record names: "
                     "its checksum (SHA-256) differs.", **changes)
    assert error.stage == "workspace"
    assert _state(root, sources) == was and os.listdir(sources) == []


@pytest.mark.parametrize("path", ["workspace/kg.json", "workspace/train_samples.json"])
def test_a_workspace_file_its_split_manifest_does_not_bind_fails_into_either_workspace(
        made, drive, b, path):
    """An intact bound file (``kg.json``, or one of the samples: review Q3-R7
    asked for each, not one) its split manifest does not bind fails into an
    existing workspace by its digest here (S5), as into a new one by the
    readers on its staging."""
    _import(_copy(made, drive, "workspace", "first"), b)
    package = _copy(made, drive, "gene", "unbound")
    restamp(package, path, (package / path).read_bytes() + b" ")
    root, sources = b
    was = _state(root, sources)
    error = _refused(package, b, "differs",
                     f"{path} is not the file its split manifest binds: its checksum "
                     "(SHA-256) differs.", name=None, into="fixture",
                     job_id="package_import-20261201-000000-f8f8f8")
    assert error.stage == "workspace"
    _refused(package, b, "workspace", "the package's workspace does not pass its own checks",
             name="other", job_id="package_import-20261201-000000-f9f9f9")
    assert _state(root, sources) == was


@pytest.mark.parametrize("role, path, words, kept", [
    ("mondo", "sources/mondo.obo", "No source file was added.", []),
    ("phenotype_hpoa", "sources/phenotype.hpoa", "Added before it stopped: 2 source files.",
     ["hpo", "mondo"]),
], ids=["the first role", "the third role"])
def test_other_bytes_received_after_the_pass_stop_the_import_there_and_say_what_was_kept(
        made, drive, b, monkeypatch, role, path, words, kept):
    """The residual of I.3.2: the drive gives other bytes of a source at its
    acquisition than the pass hashed. The import fails there (``differs``):
    nothing of the workspace is added, no later source is acquired, and the
    source files kept before it stay, counted in the words (review Q3-R1: one
    batch acquired every later file too, and the words called them added
    before it stopped)."""
    import src.evaluation.package_transfer as pt

    package = _copy(made, drive, "model", "residual")
    real, asked = pt.acquire, []

    def changed_on_the_drive(root, items, **kwargs):
        asked.extend(item.role for item in items)
        if any(item.role == role for item in items):
            _flip(package, path)
        return real(root, items, **kwargs)

    monkeypatch.setattr(pt, "acquire", changed_on_the_drive)
    error = _refused(package, b, "differs",
                     f"{path} does not match the package: its checksum (SHA-256) differs. "
                     f"{words}")
    assert error.stage == "checking"
    root, sources = b
    assert os.listdir(root) == []
    assert sorted(os.listdir(sources)) == kept
    assert asked == [*["mondo", "hpo", "phenotype_hpoa"][:len(kept)], role]


# ---------------------------------------------------------------------------
# The record's words against the bytes, and the lineage (I.3.2, I.4, I.1.7)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("field, value, word", [
    ("parent_sha256", None, "parent"), ("task", "gene", "task"),
    ("family_id", "20261001-000000_base_zzzzzz", "family")], ids=["parent", "task", "family"])
@pytest.mark.parametrize("here", [False, True], ids=["added", "already here"])
def test_a_checkpoint_entry_whose_words_are_not_its_bytes_is_refused_by_file_and_field(
        world, made, drive, b, field, value, word, here):
    """A record whose entry for the child's ``last.pt`` says another parent
    (one the carried base holds), task or family than the file's own record:
    refused at ``models`` by the run, the file and the word, for a run the
    import adds and for one already here, whose files here are read for it."""
    changes = {}
    if here:
        _import(_copy(made, drive, "model", "first"), b)
        changes = {"name": None, "into": "fixture",
                   "job_id": "package_import-20261201-000000-fafafa"}
    package = _copy(made, drive, "model", "words")
    record = record_of(package)
    child = world.runs["disease"]
    entry = next(c for r in record["runs"] if r["name"] == child for c in r["checkpoints"]
                 if c["file"] == "last.pt")
    if field == "parent_sha256":
        value = next(c["sha256"] for r in record["runs"] if r["name"] == world.runs["base"]
                     for c in r["checkpoints"] if c["sha256"] != entry["parent_sha256"])
    entry[field] = value
    write_record(package, record)
    root, sources = b
    was = _state(root, sources)
    error = _refused(package, b, "run", f"the run {child} holds last.pt, whose {word} is not "
                                        "the one its package record lists.", **changes)
    assert error.stage == "models"
    assert _state(root, sources) == was


def test_the_import_record_keeps_every_generation_carried_ones_said_so(world, made, drive, b):
    """I.1.7: the child alone keeps its base as the package's lineage
    (``carried: false``) under the run it carried; the whole chain carried
    keeps both as carried."""
    from src.kg.package_format import read_import_records

    base, child = world.runs["base"], world.runs["disease"]
    _import(_copy(made, drive, "child", "child"), b)
    root, _sources = b
    (record,) = read_import_records(root / "fixture")
    assert [(g["run"], g["carried"]) for g in record["lineage"]] == [(base, False), (child, True)]
    _import(_copy(made, drive, "model", "whole"), b, name="whole",
            job_id="package_import-20261201-000000-fbfbfb")
    (record,) = read_import_records(root / "whole")
    assert [(g["run"], g["carried"]) for g in record["lineage"]] == [(base, True), (child, True)]


def test_a_lineage_the_child_s_bytes_do_not_name_is_refused(world, made, drive, b):
    """A record restamped to agree with itself, its lineage's base renamed and
    the child's entries naming it, over a child whose bytes name the real
    base: the junction its bytes do not confirm is refused at ``models``."""
    package = _copy(made, drive, "child", "junction")
    record = record_of(package)
    base, child, other = world.runs["base"], world.runs["disease"], "20261001-000000_base_cccccc"
    record["lineage"][-1]["run"] = other
    for run in record["runs"]:
        for entry in run["checkpoints"]:
            if entry["parent_run"] == base:
                entry["parent_run"] = other
    write_record(package, record)
    error = _refused(package, b, "run", f"the run {child} names its parent {base} (",
                     "), which the package's lineage does not hold.")
    assert error.stage == "models"
    _untouched(b)


# ---------------------------------------------------------------------------
# Test results (I.3.3 to I.3.6)
# ---------------------------------------------------------------------------
def test_without_a_registry_the_results_are_not_added_and_the_rest_is_imported(
        made, drive, b, tmp_path):
    from src.evaluation.package_results import NO_REGISTRY
    from src.utils.job_progress import read_progress

    package = _copy(made, drive, "results", "results")
    progress = tmp_path / f"{JOB}.progress.json"
    done = _run_command(_argv(_request(package, b), progress))
    assert done.returncode == 0, done.stderr[-2000:]
    run_id = _member_of(package, f"results/{LABEL}/", "report.json").split("/")[2]
    assert "Test results: 0 added, 0 here already." in done.stdout
    assert f"Test result {LABEL}/{run_id}: not added. {NO_REGISTRY}" in done.stdout
    item = read_progress(progress)["items"]["results"]
    assert (item["level"], item["reason"], item["counts"]) == (
        "not_added", NO_REGISTRY, {"not_added": 1})
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()


def test_with_a_registry_each_result_is_checked_added_marked_and_registered(
        world, made, drive, b, reg):
    from src.evaluation.report_store import IMPORTED_FILE
    from src.evaluation.sidecar import read_ledger

    package = _copy(made, drive, "results", "results")
    said = _Said()
    result = _import(package, b, progress=said, registry=reg)
    ((label, run_id, state, why),) = result.results
    assert (label, state, why) == (LABEL, "added", None)
    run = reg / "versions" / LABEL / "reports" / run_id
    assert (run / IMPORTED_FILE).is_file()
    for name in ("report.json", "ranks.json"):
        assert sha(run / name) == sha(package / "results" / LABEL / run_id / name)
    root, _sources = b
    ledger, _ = read_ledger(root / "fixture" / "runs" / LAYOUT / world.runs["disease"]
                            / "checkpoints" / "evaluations.json")
    assert [record["run_id"] for record in ledger["records"]] == [run_id]
    assert said.stages.index("models") < said.stages.index("results") < said.stages.index(
        "published")
    assert said.items[f"results:{LABEL}"] == "added"
    assert said.said[f"results:{LABEL}"]["counts"] == {
        "added": 1, "already_here": 0, "not_added": 0, "not_registered": 0}
    assert not (reg / ".incoming").exists()


def test_a_label_holding_other_data_here_is_not_added_and_the_rest_is_imported(
        made, drive, b, reg):
    (reg / "versions" / LABEL).mkdir(parents=True)
    result = _import(_copy(made, drive, "results", "results"), b, registry=reg)
    ((label, _run_id, state, why),) = result.results
    assert (label, state) == (LABEL, "not_added")
    assert why == f"{LABEL}: a data version of this name here holds other data."
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert list((reg / "versions" / LABEL).iterdir()) == []
    assert not (reg / ".incoming").exists()


def test_a_registry_that_cannot_be_used_leaves_the_results_not_added(made, drive, b,
                                                                    tmp_path):
    result = _import(_copy(made, drive, "results", "results"), b,
                     registry=tmp_path / "no-registry-here")
    ((_label, _run_id, state, why),) = result.results
    assert state == "not_added" and why.startswith("the results registry cannot be used (")
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()


@pytest.mark.parametrize("here, into", [("nothing", "new"), ("other data", "new"),
                                        ("nothing", "existing")])
def test_a_tampered_report_restamped_fails_the_whole_import_at_step_4(made, drive, b, reg,
                                                                      here, into):
    """A report changed and restamped in the record passes the pass (its bytes
    are the listed ones) and fails the registry's own check, whether it would
    be added or its label here holds other data (the owner's decision 6;
    review Q2-R4), into a new workspace and one here alike (review Q3-R3):
    the whole import fails, no source is kept (step 4 comes before the
    acquisition), and run by hand it leaves no ``<registry>/.incoming``."""
    changes = {}
    if into == "existing":
        _import(_copy(made, drive, "workspace", "first"), b)
        changes = {"name": None, "into": "fixture",
                   "job_id": "package_import-20261201-000000-fdfdfd"}
    root, sources = b
    before = _state(root)
    package = _copy(made, drive, "results", "tampered")
    path = _member_of(package, f"results/{LABEL}/", "report.json")
    report = json.loads((package / path).read_text())
    report["manifest"]["cohort_version"]["label"] = "another"
    restamp(package, path, json.dumps(report).encode())
    if here == "other data":
        (reg / "versions" / LABEL).mkdir(parents=True)
    was = _state(reg)
    done = _run_command(_argv(_request(package, b, registry=reg, **changes)))
    assert done.returncode == 1, done.stdout[-2000:]
    assert done.stderr.strip().splitlines()[-1].startswith(
        f"Not imported: the package's test results do not pass their own checks: {path}: it "
        "records another data version than the one it is kept under")
    assert _state(root) == before and os.listdir(sources) == []
    assert _state(reg) == was and not (reg / ".incoming").exists()


def test_a_model_and_its_test_results_move_through_the_runner(world, tmp_path, monkeypatch):
    """Through the real runner, with the results registry's staging among the
    import's owned paths: B's registry holds the run, marked, its bytes A's,
    and the job's item counts it added."""
    from src.config.server_settings import ENV_REGISTRY
    from src.evaluation.report_store import IMPORTED_FILE

    b_registry = tmp_path / "b" / "registry"
    b_registry.mkdir(parents=True)
    monkeypatch.setenv(ENV_REGISTRY, str(b_registry))
    _b_workspace, _sources, status = _round_trip(
        tmp_path, world.workspace, (world.runs["base"], world.runs["disease"]),
        world.runs["disease"], a_registry=world.registry, b_registry=b_registry)
    (run,) = (b_registry / "versions" / LABEL / "reports").glob("*-*-*")
    a_run = world.registry / "versions" / LABEL / "reports" / run.name
    assert (run / IMPORTED_FILE).is_file()
    assert {name: sha(run / name) for name in ("report.json", "ranks.json")} == {
        name: sha(a_run / name) for name in ("report.json", "ranks.json")}
    assert status["progress"]["items"][f"results:{LABEL}"]["counts"]["added"] == 1


def test_a_drive_replaced_or_failing_during_the_pass_is_said_at_reading(made, drive, b,
                                                                       monkeypatch):
    """The pass binds the drive before each member (I.3.2): one replaced while
    it is read stops the import at ``reading``, as one that fails to read a
    member does, naming it."""
    import src.evaluation.package_transfer as pt

    package = _copy(made, drive, "model", "pulled")
    real, calls = pt._same_device, []

    def replaced_later(folder, device):
        calls.append(folder)
        return len(calls) < 4 and real(folder, device)

    monkeypatch.setattr(pt, "_same_device", replaced_later)
    error = _refused(package, b, "drive_gone", "the drive was removed or replaced.")
    assert error.stage == "reading"
    monkeypatch.setattr(pt, "_same_device", real)
    real_check = pt.check_member

    def failing(source, **kwargs):
        if kwargs["shown"] == "workspace/kg.json":
            raise OSError(errno.EIO, "Input/output error")
        return real_check(source, **kwargs)

    monkeypatch.setattr(pt, "check_member", failing)
    error = _refused(package, b, "drive_gone", "the drive could not be read at "
                                               "workspace/kg.json. Plug it in and import again.")
    assert error.stage == "reading"
    _untouched(b)


def test_a_package_without_test_results_says_nothing_of_them(made, drive, b, reg, monkeypatch):
    """`package_results` is reached only for a record that holds results
    (I.7.2 item 4): an import of one that holds none makes no staging in the
    registry, stages and commits nothing, says no ``results`` item and leaves
    the registry untouched, given or not."""
    import src.evaluation.package_results as pr

    def never(*args, **kwargs):
        raise AssertionError("package_results was reached for a record without results")

    for name in ("owned_staging", "stage", "commit"):
        monkeypatch.setattr(pr, name, never)
    said = _Said()
    result = _import(_copy(made, drive, "model", "plain"), b, progress=said, registry=reg)
    assert result.results == ()
    assert not [key for key in said.items if key.startswith("results")]
    assert list(reg.iterdir()) == []


def test_a_result_this_import_adds_outside_the_deployment_s_registry_is_kept_not_registered(
        made, drive, b, reg, monkeypatch):
    from src.config.server_settings import ENV_REGISTRY

    monkeypatch.delenv(ENV_REGISTRY)
    said = _Said()
    result = _import(_copy(made, drive, "results", "results"), b, progress=said, registry=reg)
    ((_label, _run_id, state, why),) = result.results
    assert (state, why) == ("added", "kept, not registered: not the deployment's registry")
    assert said.items[f"results:{LABEL}"] == "added"
    assert said.said[f"results:{LABEL}"]["counts"]["not_registered"] == 1


def test_results_alone_added_to_a_workspace_here_are_committed_under_the_held_cancel(
        world, made, drive, b, reg, monkeypatch):
    """Every run of the package already here, its test results new: the
    results are checked against the checkpoints found here, committed with
    SIGINT held as any first publish is (I.3.6 step 1), and registered beside
    the checkpoint here."""
    import src.evaluation.package_transfer as pt
    from src.evaluation.sidecar import read_ledger

    _import(_copy(made, drive, "model", "first"), b)
    held = []
    real = pt.hold_cancel
    monkeypatch.setattr(pt, "hold_cancel", lambda progress: held.append(1) or real(progress))
    result = _import(_copy(made, drive, "results", "results"), b, progress=_Said(),
                     registry=reg, name=None, into="fixture",
                     job_id="package_import-20261201-000000-fcfcfc")
    assert {state for _l, _n, state in result.runs} == {"already_here"}
    ((_label, run_id, state, why),) = result.results
    assert (state, why) == ("added", None) and held == [1]
    root, _sources = b
    ledger, _ = read_ledger(root / "fixture" / "runs" / LAYOUT / world.runs["disease"]
                            / "checkpoints" / "evaluations.json")
    assert [record["run_id"] for record in ledger["records"]] == [run_id]


def test_a_commit_that_publishes_nothing_gives_the_held_cancel_back(made, drive, b, monkeypatch):
    """Into a workspace here, every run of the package meets a run of its name at the
    publish (``not_added``), so nothing is published: SIGINT is held from the last check as
    for any publish, then given back (`hold_cancel`'s release), the process's own handler
    again, and a SIGINT that landed in that moment is a cancel, nothing added. *The
    integration's review, P1 (2026-12-02): the hold was given back only on an error, so the
    child kept SIGINT held to its end and a cancel in that moment ended as published.*"""
    import src.evaluation.package_transfer as pt

    _import(_copy(made, drive, "workspace", "first"), b)
    root, _sources = b
    ws = root / "fixture"
    before, mine, held = tree(ws), signal.getsignal(signal.SIGINT), []
    real = pt.hold_cancel
    monkeypatch.setattr(pt, "hold_cancel", lambda progress: held.append(1) or real(progress))
    monkeypatch.setattr(pt, "_publish_run", lambda workspace, staged, run, manifest: (
        "not_added", "another run of this name appeared meanwhile"))
    result = _import(_copy(made, drive, "model", "model"), b, progress=_Said(), name=None,
                     into="fixture", job_id="package_import-20261201-000000-f1f1f1")
    assert {state for _l, _n, state in result.runs} == {"not_added"} and held == [1]
    assert signal.getsignal(signal.SIGINT) is mine
    assert tree(ws) == before

    def cancelled(workspace, staged, run, manifest):
        signal.raise_signal(signal.SIGINT)  # the operator's Cancel, in the held moment
        return "not_added", "another run of this name appeared meanwhile"

    monkeypatch.setattr(pt, "_publish_run", cancelled)
    with pytest.raises(KeyboardInterrupt):
        _import(_copy(made, drive, "model", "again"), b, progress=_Said(), name=None,
                into="fixture", job_id="package_import-20261201-000000-f2f2f2")
    assert signal.getsignal(signal.SIGINT) is mine and held == [1, 1]
    assert tree(ws) == before


def test_the_command_refuses_a_registry_named_by_a_relative_path(pkg, b):
    done = _run_command(_argv(_request(pkg(), b)) + ["--registry", "relative"])
    assert done.returncode == 2 and "--registry relative is not an absolute path" in done.stderr
    _untouched(b)


# ---------------------------------------------------------------------------
# Test results: each way out of the results' stage and commit (I.3.5, I.3.6;
# review Q3-R2, Q3-R4 to Q3-R7)
# ---------------------------------------------------------------------------
def test_a_results_member_changed_after_the_pass_is_refused_as_it_is_staged(
        made, drive, b, reg, monkeypatch):
    """`copy_member` keeps its check as a defence (I.3.2): a results member
    the drive changes after the pass is refused as it is copied into the
    registry's staging (``differs`` at ``results``), naming it; nothing is
    added and no ``<registry>/.incoming`` is left (review Q3-R2: only the
    order of the clauses kept it from reading as a registry that cannot be
    used, and the import from going on)."""
    import src.evaluation.package_transfer as pt

    package = _copy(made, drive, "results", "late")
    path = _member_of(package, f"results/{LABEL}/", "ranks.json")
    real = pt._check_members

    def then_changed(manifest, root, device, progress):
        real(manifest, root, device, progress)
        _flip(package, path)

    monkeypatch.setattr(pt, "_check_members", then_changed)
    error = _refused(package, b, "differs",
                     f"{path} does not match the package: its checksum (SHA-256) differs.",
                     registry=reg)
    assert error.stage == "results"
    _untouched(b)
    assert list(reg.iterdir()) == []


def test_a_registry_refused_after_its_staging_was_made_leaves_the_results_not_added(
        made, drive, b, reg, monkeypatch):
    """I.3.5: a registry that refuses once the job's staging is in it is one
    that cannot be used: the results are not added, in its words, and the
    model is imported."""
    import src.evaluation.package_results as pr
    from src.evaluation.cohort_registry import RegistryRefused

    def refused(*args, **kwargs):
        raise RegistryRefused("the registry was replaced meanwhile.")

    monkeypatch.setattr(pr, "stage", refused)
    result = _import(_copy(made, drive, "results", "results"), b, registry=reg)
    ((_label, _run_id, state, why),) = result.results
    assert (state, why) == ("not_added", "the results registry cannot be used (the registry "
                                         "was replaced meanwhile.)")
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert list(reg.iterdir()) == []


def test_any_other_refusal_of_the_results_stage_fails_the_import(made, drive, b, reg,
                                                                 monkeypatch):
    """Review Q3-R2: only the registry's own refusal (`RegistryRefused`) reads
    as a registry that cannot be used; any other ``ValueError`` of the
    results' stage fails the import, nothing added, no staging left."""
    import src.evaluation.package_results as pr

    def broken(*args, **kwargs):
        raise ValueError("a reader here refuses what it was given")

    monkeypatch.setattr(pr, "stage", broken)
    with pytest.raises(ValueError, match="a reader here refuses"):
        _import(_copy(made, drive, "results", "results"), b, registry=reg)
    _untouched(b)
    assert list(reg.iterdir()) == []


def test_a_registry_disk_that_fills_while_the_results_are_staged_is_said(
        made, drive, b, reg, monkeypatch):
    """The registry's disk filling while the results are copied into its
    staging (review Q3-R7): ``no_space`` at ``results``, in its words, nothing
    added, no ``<registry>/.incoming`` left."""
    import src.evaluation.package_results as pr

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(pr, "copy_member", full)
    error = _refused(_copy(made, drive, "results", "results"), b, "no_space",
                     "the results registry's disk filled while the test results were copied.",
                     registry=reg)
    assert error.stage == "results"
    _untouched(b)
    assert list(reg.iterdir()) == []


def test_this_job_s_staging_in_the_registry_already_refuses_and_is_left_as_it_is(
        made, drive, b, reg):
    """`<registry>/.incoming/<job_id>` there before the job (review Q3-R7):
    refused in its words (``usage``) before anything is staged, and that
    folder is left as it was."""
    staging = reg / ".incoming" / JOB
    staging.mkdir(parents=True)
    (staging / "left").write_text("not this job's to remove")
    error = _refused(_copy(made, drive, "results", "results"), b, "usage",
                     "this job's staging is in the results registry already.", registry=reg)
    assert error.stage == "reading"
    assert (staging / "left").read_text() == "not this job's to remove"
    assert os.listdir(reg / ".incoming") == [JOB] and os.listdir(staging) == ["left"]
    _untouched(b)


@pytest.mark.parametrize("kind", ["a file", "a link leading nowhere", "a link to a folder"])
def test_a_registry_whose_incoming_is_not_a_folder_leaves_the_results_not_added(
        made, drive, b, reg, tmp_path, kind):
    """``<registry>/.incoming`` that is not a folder here: a registry that
    cannot be used (I.3.5), so the results are not added, saying what it is,
    the model is imported, and it is left as it was (review Q3-R5: a file or a
    link leading nowhere refused every import as "this job's staging is in
    the results registry already")."""
    incoming = reg / ".incoming"
    if kind == "a file":
        incoming.write_text("a file")
    elif kind == "a link leading nowhere":
        incoming.symlink_to(tmp_path / "nowhere")
    else:
        (tmp_path / "elsewhere").mkdir()
        incoming.symlink_to(tmp_path / "elsewhere")
    result = _import(_copy(made, drive, "results", "results"), b, registry=reg)
    ((_label, _run_id, state, why),) = result.results
    said = "is a link: " if kind == "a link to a folder" else "is not a folder. "
    assert state == "not_added"
    assert why.startswith(f"the results registry cannot be used "
                          f"({reg.resolve() / '.incoming'} {said}"), why
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert os.listdir(reg) == [".incoming"]
    if kind == "a file":
        assert incoming.read_text() == "a file"
    else:
        assert incoming.is_symlink()
    assert not (tmp_path / "nowhere").exists()
    assert kind != "a link to a folder" or os.listdir(tmp_path / "elsewhere") == []


#: The import command with the test results' commit failing after
#: ``published`` (PKG_FAIL: the registry refusing then, or its disk failing).
FAILING_COMMIT = textwrap.dedent('''
    import errno, os, runpy, sys
    sys.path.insert(0, {repo!r})
    import src.evaluation.package_results as pr
    from src.evaluation.cohort_registry import RegistryRefused
    def failing(*args, **kwargs):
        if os.environ["PKG_FAIL"] == "refused":
            raise RegistryRefused("the registry was replaced meanwhile.")
        raise OSError(errno.EIO, "Input/output error")
    pr.commit = failing
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.mark.parametrize("fail, why", [
    ("refused", "registry cannot be used (the registry was replaced meanwhile.)"),
    # A disk error by its class and step, never its text (N3 fix round 5, the sweep; it
    # pinned "([Errno 5] Input/output error)").
    ("disk", "registry cannot be used: the test results could not be written to it (the "
             "system could not write it); Ask the administrator to check the service log for "
             "the cause, then try again.")], ids=["refused", "disk"])
def test_a_results_commit_failing_after_published_leaves_them_not_added_and_exits_0(
        made, drive, b, reg, tmp_path, fail, why):
    """I.3.6: test results never make exit 1 but through step 4's checks. A
    commit that fails once the model is published leaves every result not
    added, said by the job's item and the command, which exits 0 with the
    model imported (review Q3-R4)."""
    from src.utils.job_progress import PUBLISHED, read_progress

    package = _copy(made, drive, "results", "results")
    run_id = _member_of(package, f"results/{LABEL}/", "report.json").split("/")[2]
    driver = tmp_path / "failing_commit.py"
    driver.write_text(FAILING_COMMIT.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{JOB}.progress.json"
    done = _run_command(_argv(_request(package, b, registry=reg), progress), script=driver,
                        PKG_FAIL=fail)
    assert done.returncode == 0, done.stderr[-2000:]
    why = f"the results {why}"
    assert "Errno" not in done.stdout and "Input/output error" not in done.stdout
    assert "Test results: 0 added, 0 here already." in done.stdout
    assert f"Test result {LABEL}/{run_id}: not added. {why}" in done.stdout
    status = read_progress(progress)
    assert status["stage"] == PUBLISHED
    item = status["items"][f"results:{LABEL}"]
    assert (item["level"], item["reason"], item["counts"]["not_added"]) == ("not_added", why, 1)
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    assert not (reg / ".incoming").exists()


def test_results_of_a_model_not_added_at_the_publish_are_not_added(
        made, drive, b, reg, monkeypatch):
    """Into a workspace here, a run of the package's name appears at the
    publish, so its model is not added: the test results it measured are not
    added either (I.3.3 check 5 holds at the commit, not only at the stage),
    and the registry gains nothing (review Q3-R6: they were added, "kept, not
    registered")."""
    import src.evaluation.package_transfer as pt

    _import(_copy(made, drive, "workspace", "first"), b)
    monkeypatch.setattr(pt, "_publish_run", lambda workspace, staged, run, manifest: (
        "not_added", "another run of this name appeared meanwhile"))
    said = _Said()
    result = _import(_copy(made, drive, "results", "results"), b, progress=said, registry=reg,
                     name=None, into="fixture", job_id="package_import-20261201-000000-fefefe")
    assert {state for _layout, _name, state in result.runs} == {"not_added"}
    ((label, run_id, state, why),) = result.results
    assert (label, state, why) == (LABEL, "not_added", f"{LABEL}/{run_id}: its model was not "
                                                       "added.")
    assert said.items[f"results:{LABEL}"] == "not_added"
    assert said.said[f"results:{LABEL}"]["counts"] == {
        "added": 0, "already_here": 0, "not_added": 1, "not_registered": 0}
    assert list(reg.iterdir()) == []


# ---------------------------------------------------------------------------
# N3 fix round 5 (BACKLOG 122): a failure of the system the import's words do not name is
# said by its class, never its text
# ---------------------------------------------------------------------------
#: A driver for the real command: the import record's staging file (``package-import-…``,
#: created beside the record in the workspace's staging) refused with
#: ``OSError(N3_ERRNO, N3_MARK)``.
RECORD_REFUSED = textwrap.dedent('''\
    import errno, os, runpy, sys
    sys.path.insert(0, {repo!r})
    mark, code = os.environ["N3_MARK"], getattr(errno, os.environ["N3_ERRNO"])
    real = os.open
    def opener(path, flags, *args, **kwargs):
        if flags & os.O_CREAT and os.path.basename(str(path)).startswith("package-import-"):
            raise OSError(code, mark, str(path))
        return real(path, flags, *args, **kwargs)
    os.open = opener
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.mark.parametrize("errno_name, how", [("EMFILE", "in-process"), ("EIO", "child"),
                                             ("EACCES", "child")])
def test_the_command_says_a_failure_of_the_system_by_its_class_never_its_text(
        pkg, b, tmp_path, monkeypatch, capsys, errno_name, how):
    """**N3 fix round 5, P5-2's shared root, the import's last words** (BACKLOG 122; the
    cross-layer step's F2): an `OSError` the import's words do not name (here the import
    record's write in the workspace's staging, refused) reached the command's last resort,
    which printed "Not imported: <strerror>." (the job's last words, which the end card
    draws), recorded no refusal and logged nothing. Now the command says it by its class with
    the class's step, records it with the class's code, logs the exception once and adds
    nothing; without the fault the same import goes. EMFILE runs the command's own `main` in
    this process; EIO and EACCES run the command as a child."""
    import runpy

    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from src.utils.job_progress import read_progress
    from tests.fixtures.refused_reads import CLASSES

    package = pkg()
    request = _request(package, b)
    marker, refused = f"N3R5_IMPORT_{errno_name}", CLASSES[errno_name]
    said = system_refusals.words(refused, "read or write")
    words = f"a file of this import could not be read or written ({said})."
    last = f"Not imported: {words} {system_refusals.next_step(refused)}"
    if how == "in-process":
        real = os.open

        def opener(path, flags, *args, **kwargs):
            if flags & os.O_CREAT and os.path.basename(str(path)).startswith("package-import-"):
                raise OSError(errno.EMFILE, marker, str(path))
            return real(path, flags, *args, **kwargs)

        main = runpy.run_path(str(SCRIPT), run_name="n3_import_package")["main"]
        capsys.readouterr()
        with monkeypatch.context() as patched:
            patched.setattr(os, "open", opener)
            code = main(_argv(request))
        out = capsys.readouterr()
        assert code == 1, out
        assert out.err.strip().splitlines()[-1] == last, out.err[-2000:]
        assert marker not in out.err.strip().splitlines()[-1]
    else:
        driver = tmp_path / "refusing.py"
        driver.write_text(RECORD_REFUSED.format(repo=str(REPO), script=str(SCRIPT)))
        progress = tmp_path / f"{JOB}.progress.json"
        done = _run_command(_argv(request, progress), script=driver, N3_MARK=marker,
                            N3_ERRNO=errno_name)
        assert done.returncode == 1, done.stderr[-2000:]
        assert done.stderr.strip().splitlines()[-1] == last, done.stderr[-2000:]
        assert (done.stdout + done.stderr).count(marker) == 1, done.stderr[-2000:]
        item = read_progress(progress)["items"]["refusal"]
        assert (item["level"], item["reason"], item["cause"]) == (
            "refused", words, READ_REFUSED[refused]), item
    root, _sources = b
    assert os.listdir(root) == [], os.listdir(root)
    again = _run_command(_argv(request))
    assert again.returncode == 0, again.stderr[-2000:]


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_a_run_whose_placing_the_system_refuses_is_not_added_by_its_class(
        world, pkg, b, monkeypatch, caplog, errno_name):
    """**N3 fix round 5, the import's run placing** (BACKLOG 122; the cross-layer step's F2,
    `package_transfer._publish_run`): a checked run whose rename into the workspace the
    system refused was "not_added" with the reason "it could not be placed (<strerror>)",
    which the job's progress holds. Now the reason is its class and the class's step, the
    exception logged once; the next import adds the run."""
    import logging

    import src.evaluation.package_transfer as pt
    from src.config import system_refusals
    from src.config.system_refusals import SAID
    from tests.fixtures.refused_reads import CLASSES

    _import(pkg("workspace"), b, name="fixture")
    root, _sources = b
    marker, refused = f"N3R5_PLACE_{errno_name}", CLASSES[errno_name]
    real = pt.publish_directory

    def publish(staged, target):
        if Path(target).parent.name == LAYOUT:
            raise OSError(getattr(errno, errno_name), marker, str(target))
        return real(staged, target)

    said, gene = _Said(), pkg("gene")
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(pt, "publish_directory", publish)
        result = _import(gene, b, name=None, into="fixture", progress=said,
                         job_id="package_import-20261201-000000-f5f5f5")
    assert {state for _l, _n, state in result.runs} == {"not_added"}
    reasons = {key: said.said[key].get("reason") for key in said.said if key.startswith("run:")}
    assert set(reasons.values()) == {
        f"it could not be placed ({system_refusals.words(refused, 'place')}); "
        f"{system_refusals.next_step(refused)}"}, reasons
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == len(reasons), [rec.getMessage() for rec in caplog.records]
    # K01 part 2 close-out, ID2-1 (2026-12-21): marked as said, so a job's tail keeps no
    # "An unexpected error" line beside the run's words.
    assert all(getattr(rec, SAID, False) for rec in logged), logged
    again = _import(gene, b, name=None, into="fixture",
                    job_id="package_import-20261201-000000-f6f6f6")
    assert {state for _l, _n, state in again.runs} == {"added"}


@pytest.mark.parametrize("step", ["staging", "commit"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_a_registry_step_the_system_refuses_leaves_the_results_not_added_by_its_class(
        made, drive, b, reg, monkeypatch, caplog, step, errno_name):
    """**N3 fix round 5, the sweep: the import's test results** (BACKLOG 122): a results
    registry whose step the system refused (this job's folder in it, ``.incoming``, not made;
    the results' commit not written) left the results not added with "the results registry
    cannot be used (<the system's text>)", which the job's progress holds and the import's
    end shows under Details. Now the reason says the step by its class and the class's next
    step, the exception logged once; the model is imported, and without the fault the same
    package adds its results."""
    import logging

    import src.evaluation.package_results as pr
    from src.config import system_refusals
    from src.config.system_refusals import SAID
    from src.evaluation.package_transfer import REGISTRY_UNUSABLE
    from tests.fixtures.refused_reads import CLASSES

    marker, refused = f"N3R5_REGISTRY_{step}_{errno_name}", CLASSES[errno_name]
    code = getattr(errno, errno_name)
    if step == "staging":
        real = Path.mkdir

        def made_dir(self, *args, **kwargs):
            if self == reg / ".incoming":
                raise OSError(code, marker, str(self))
            return real(self, *args, **kwargs)

        target, verb, what = Path, "mkdir", ("this job's folder in it could not be made",
                                             system_refusals.CREATE)
        fault = made_dir
    else:
        def fault(staged, registry, *args, **kwargs):
            raise OSError(code, marker, str(registry / "versions"))

        target, verb, what = pr, "commit", ("the test results could not be written to it",
                                            system_refusals.WRITE)
    said = _Said()
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(target, verb, fault)
        result = _import(_copy(made, drive, "results", "results"), b, progress=said,
                         registry=reg)
    ((label, _run_id, state, why),) = result.results
    words = (f"{REGISTRY_UNUSABLE}: {what[0]} ({system_refusals.words(refused, what[1])}); "
             f"{system_refusals.next_step(refused)}")
    assert (state, why) == ("not_added", words), why
    item = said.said[f"results:{label}"] if step == "commit" else said.said["results"]
    assert item["reason"] == words and marker not in str(said.said)
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1 and str(reg) in logged[0].getMessage(), \
        [rec.getMessage() for rec in caplog.records]
    assert getattr(logged[0], SAID, False), "marked as said (ID2-1, 2026-12-21)"
    root, _sources = b
    assert (root / "fixture" / "split_manifest.json").is_file()
    shutil.rmtree(root / "fixture")
    again = _import(_copy(made, drive, "results", "again"), b, registry=reg,
                    job_id="package_import-20261201-000000-f7f7f7")
    assert [state for _l, _r, state, _w in again.results] == ["added"]


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_a_gene_fixture_whose_read_the_system_refuses_is_said_by_its_class(
        world, pkg, b, monkeypatch, caplog, errno_name):
    """**N3 fix round 5, the sweep: the import's gene fixture** (BACKLOG 122): the import's
    read of the gene fixture it copied into its staging, refused by the system, was said
    "the package's gene fixture does not pass its own checks: <the system's text>", the job's
    last words and its end's Why. Now the import is refused by its class at the workspace
    step (`refused_by_system`: the class's code, whose next step a page and the last words
    say), the exception logged once, the workspace as it was; without the fault the same
    import adds the fixture."""
    import logging

    import src.evaluation.package_transfer as pt
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from tests.fixtures.refused_reads import CLASSES

    _import(pkg("workspace"), b, name="fixture")
    root, _sources = b
    ws = root / "fixture"
    shutil.rmtree(ws / "derived")
    before = tree(ws)
    marker, refused = f"N3R5_FIXTURE_{errno_name}", CLASSES[errno_name]
    real = pt.read_gene_fixture

    def read(folder, *args, **kwargs):
        if _in_staging(folder):
            raise OSError(getattr(errno, errno_name), marker, str(folder / "task_fixture.json"))
        return real(folder, *args, **kwargs)

    gene = pkg("gene")
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(pt, "read_gene_fixture", read)
        error = _refused(gene, b, READ_REFUSED[refused],
                         name=None, into="fixture", job_id="package_import-20261201-000000-f8f8f8")
    assert error.words == ("the package's gene fixture could not be read on this server "
                           f"({system_refusals.words(refused, system_refusals.READ)})."), \
        error.words
    assert error.stage == "workspace" and marker not in error.words
    assert pt.refusal_words(error) == f"{error.words} {system_refusals.next_step(refused)}"
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
    assert tree(ws) == before
    result = _import(gene, b, name=None, into="fixture",
                     job_id="package_import-20261201-000000-f9f9f9")
    assert result.fixture == "added"


def _in_staging(folder) -> bool:
    """Whether `folder` is in an import's staging (``<workspace>/.incoming/<job>/…``)."""
    from src.kg import source_store

    return source_store.INCOMING in Path(folder).parts


# ---------------------------------------------------------------------------
# N3 fix round 6 (BACKLOG 122): the import job's own check of a workspace here, and of the
# new workspace it staged, a read of its split_manifest.json or its dataset record refused
# ---------------------------------------------------------------------------
def _ended_import_card(job_id, package, b, error, stage):
    from src.evaluation.package_transfer import record_refusal
    from src.webui.components import package_panel as pp

    root, sources = b
    recorded = _Said()
    record_refusal(recorded, error)
    job = {"job_id": job_id, "kind": "package_import", "status": "failed",
           "started": "2026-12-20T07:40:00Z", "ended": "2026-12-20T07:45:00Z",
           "error_message": None,
           "inputs": {"transfer_dir": str(package.parent), "sources_dir": str(sources),
                      "workspaces_root": str(root)},
           "progress": {"stage": stage, "items": {
               "refusal": {"level": "refused", **recorded.said["refusal"]}}},
           "after_publish": False}
    return _plain(pp.import_ended_html(pp._with_roots(job)))


def _plain(html: str) -> str:
    import re
    from html import unescape

    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def _refusing_open(monkeypatch, target, code, marker):
    """`Path.open` of `target` (a callable telling the file) refused with ``OSError(code,
    marker)``; every other open the real one."""
    real = Path.open

    def opener(self, *args, **kwargs):
        if target(Path(self)):
            raise OSError(code, marker, str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opener)


_READ_FILES = {"manifest": ("split_manifest.json", "split_manifest.json"),
               "record": ("kg.provenance.json", "the dataset record kg.provenance.json")}


@pytest.mark.parametrize("read", ["manifest", "record"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_an_import_into_a_workspace_here_whose_read_the_system_refuses_says_its_class(
        pkg, b, monkeypatch, caplog, read, errno_name):
    """**N3 fix round 6, P6-1** (BACKLOG 122; the probe of wt/n3's head 5a6614b3,
    2026-12-20): an import into a workspace here checks it as it is (`_reused_workspace`,
    through `verify_workspace`), and took every exception for a workspace that fails its
    checks: a refused read of its split_manifest.json was "the workspace fixture here does not
    pass its own checks; Ref: OSError", a refused read of its dataset record (R2) R2's words
    cut before their step, reason ``workspace``, and the end card had no next step at all
    (the preview never reads the target's record, so a record the service may not read
    reached this card every time). Now the read's refusal at the workspace step, by its
    class, its reason the class's code (the card's and the last words' step the class's),
    logged once, the workspace as it was; without the fault the same import goes."""
    import logging

    import src.evaluation.package_transfer as pt
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED
    from tests.fixtures.refused_reads import CLASSES

    package = pkg()
    _import(package, b)
    root, _sources = b
    ws = root / "fixture"
    name, said_file = _READ_FILES[read]
    target = (ws / name).resolve()
    before = tree(ws)
    marker, refused = f"N3R6_IMPORT_{read}_{errno_name}", CLASSES[errno_name]
    job_id = "package_import-20261201-000000-f6f6f6"
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        _refusing_open(patched, lambda path: path.resolve() == target,
                       getattr(errno, errno_name), marker)
        error = _refused(package, b, READ_REFUSED[refused], name=None, into="fixture",
                         job_id=job_id)
    said, step = system_refusals.words(refused, "read"), system_refusals.next_step(refused)
    words = f"{said_file} in the workspace fixture here could not be read on this server ({said})."
    assert (error.words, error.stage) == (words, "workspace"), error.words
    assert pt.refusal_words(error) == f"{words} {step}"
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1 and str(target) in logged[0].getMessage(), \
        [rec.getMessage() for rec in caplog.records]
    card = _ended_import_card(job_id, package, b, error, "workspace")
    assert card.startswith(f"✕ Not imported: {words}"), card
    assert card.count(step) == 1, card
    assert [text for text in (marker, "Errno", "Error", "does not pass", "a server path")
            if text in card] == [], card
    assert tree(ws) == before
    result = _import(package, b, name=None, into="fixture",
                     job_id="package_import-20261201-000000-f7f7f7")
    assert result.created is False


@pytest.mark.parametrize("read", ["manifest", "record"])
def test_a_new_workspace_s_staged_read_the_system_refuses_is_said_by_its_class(
        pkg, b, monkeypatch, caplog, read):
    """**N3 fix round 6, P6-1, the same root at the new workspace's check** (BACKLOG 122):
    the import's check of the workspace it staged (`_new_workspace`: its split manifest, then
    `verify_workspace`) caught every exception as "the package's workspace does not pass its
    own checks", a refused read by its kind ("; Ref: PermissionError") or R2's words cut, with
    reason ``workspace``. Now the read's refusal by its class at the workspace step, its
    reason the class's code, logged once; nothing is left; without the fault it imports."""
    import logging

    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED

    package = pkg()
    root, _sources = b
    name, said_file = _READ_FILES[read]
    staged = root.resolve() / f".build-{JOB}" / name
    marker = f"N3R6_STAGED_{read}"
    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        _refusing_open(patched, lambda path: path == staged, errno.EACCES, marker)
        error = _refused(package, b, READ_REFUSED[system_refusals.PERMISSION])
    said = system_refusals.words(system_refusals.PERMISSION, "read")
    assert (error.words, error.stage) == (
        f"{said_file} in the package's workspace could not be read on this server ({said}).",
        "workspace"), error.words
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
    _untouched(b)
    assert _import(package, b).created is True


def test_a_refusal_the_import_says_by_its_class_gets_no_unexpected_line_in_its_tail(pkg, b,
                                                                                    tmp_path):
    """**K01 part 2 close-out, ID2-1** (BACKLOG 123, 2026-12-21; fix round 4's I, the same
    root): an `OSError` the import's words do not name (the import record's write in the
    workspace's staging, refused) is said by its class (`package_transfer.unnamed_refusal`,
    through `refused_by_system`), which logged the exception with its traceback unmarked: the
    job's output tail (`training_manager.OutputTail`) said "An unexpected error … Ref:
    PermissionError" beside the class's words, and the log record's own line named the
    refused file by its server path. It is marked as said now (`system_refusals.SAID`): the
    tail keeps the import's words alone; the output keeps the record for the service log."""
    from src.api.services import training_manager as tm
    from src.utils.logger import SAID_MARK, TRACEBACK_MARK

    package = pkg()
    request = _request(package, b)
    marker = "ID2_1_IMPORT"
    driver = tmp_path / "refusing.py"
    driver.write_text(RECORD_REFUSED.format(repo=str(REPO), script=str(SCRIPT)))
    progress = tmp_path / f"{JOB}.progress.json"
    done = subprocess.run([sys.executable, str(driver), *_argv(request, progress)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=300, env=_env(N3_MARK=marker, N3_ERRNO="EACCES"))
    tail = tm.OutputTail(request.job_id)
    kept = [line for printed in done.stdout.splitlines()
            for line in tail.feed(printed)] + tail.close()
    assert done.returncode == 1, done.stdout[-3000:]
    assert kept[-1].startswith("Not imported: a file of this import could not be read or "
                               "written (permission to read or write it is denied)."), kept[-3:]
    assert [line for line in kept if tm.is_unexpected_output_line(line)] == [], kept
    root, _sources = b
    assert [line for line in kept if "package-import-" in line or marker in line] == [], kept
    named = [line for line in done.stdout.splitlines()
             if "package-import-" in line or marker in line]
    assert named and all(line.startswith(SAID_MARK) for line in named), named
    assert not any(line.startswith(TRACEBACK_MARK) for line in done.stdout.splitlines())
    assert os.listdir(root) == [], os.listdir(root)
