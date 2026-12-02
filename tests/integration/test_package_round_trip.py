"""A workspace and its models moved from one server to another through the real runner (CPU).

`docs/working/packages/SPEC.md` §G.3 (the package round, 2026-12-01; lane P4).
Server A gets the four fixture sources by the real acquisition, builds its
workspace with the real ``build`` job and trains a base and a disease child on
it (`tests/fixtures/trained_children.py`). Its Models' export is
`packages.start_export`: a real child of the job runner writes the package onto
a "drive" (a folder of the test's own). Server B, with folders of its own, reads
it with `packages.preview_import` and `packages.start_import`, a real child too.
Records are open in a state directory of the test's own, and every data
location is saved and applied as Settings › Data locations does
(`data_locations.save_and_apply`), so an Apply meets the jobs as it would.

Pass condition 1: the dataset fingerprint, every checkpoint's SHA-256 and run
directory name and every source digest are the same on B, byte for byte, and
B's own consumers take them (the workspace check, the training record, Continue's
parent check, the family view). Then: everything here already is said and
refused; one flipped byte on the drive adds nothing; a cancel held in the copy
adds nothing and leaves no staging; an Apply of the transfer folder while an
export runs waits, named by the job's noun.

Module: tests/integration/test_package_round_trip.py
"""
from __future__ import annotations

import os
import shutil
import sys
import textwrap
import time
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
FIXTURE = REPO / "tests" / "fixtures" / "sources"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
ENDED = ("completed", "failed", "cancelled", "interrupted")
NAME = "fixture-disease-20261201"

#: A package job's script, held at its first member's copy until a file appears: the
#: same script, run as itself (`runpy`), with the one function it copies through
#: wrapped. READY and GO name the files, from the environment the runner passes on.
DRIVER = textwrap.dedent('''
    import os, runpy, sys, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    import src.evaluation.package_transfer as transfer
    real = transfer.copy_member
    ready, go = Path(os.environ["PKG_TEST_READY"]), Path(os.environ["PKG_TEST_GO"])
    def held(*args, **kwargs):
        if not ready.exists():
            ready.write_text("held")
            while not go.exists():
                time.sleep(0.05)
        return real(*args, **kwargs)
    transfer.copy_member = held
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def _wait(manager, job_id: str, seconds: float = 240.0) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        status = manager.job_status(job_id)
        if status is not None and status["status"] in ENDED:
            return status
        assert time.monotonic() < deadline, f"the job did not end: {status}"
        time.sleep(0.1)


def _until(path: Path, seconds: float = 120.0) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.05)


def _files(directory: Path) -> dict:
    """Every file under `directory` by its relative path, with its digest."""
    from tests.fixtures.package_world import sha

    return {path.relative_to(directory).as_posix(): sha(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def _hidden(*folders: Path) -> list:
    """Dot entries (staging) anywhere under `folders`."""
    return sorted(str(path) for folder in folders for path in Path(folder).rglob(".*"))


def _apply(**values):
    from src.api.services import data_locations
    from src.config import deployment_settings as ds

    keys = {"root": ds.KEY_WORKSPACES_ROOT, "sources": ds.KEY_SOURCES_DIR,
            "transfer": ds.KEY_TRANSFER_DIR}
    return data_locations.save_and_apply({keys[key]: str(value) for key, value in values.items()})


@pytest.fixture
def servers(tmp_path, monkeypatch):
    """Server A (sources acquired for real, a workspace built by the real
    build job, a base and a disease child trained on it), an empty drive, and
    server B's empty folders; A's locations saved and applied. One runner of
    the test's own, with records open, behind every service."""
    import src.api.services.training_manager as tm
    from src.api.services import data_locations, packages, workspace_builds
    from src.api.services.workspace_builds import BuildForm, start_build
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from tests.fixtures.trained_children import train_children

    for variable in ("SHEPHERD_WORKSPACES_ROOT", "SHEPHERD_SOURCES_DIR", "SHEPHERD_TRANSFER_DIR",
                     "SHEPHERD_INTAKE_DIR"):
        monkeypatch.delenv(variable, raising=False)
    folders = {name: tmp_path / name for name in
               ("a-workspaces", "a-sources", "drive", "b-workspaces", "b-sources", "picked")}
    for folder in folders.values():
        folder.mkdir()
    manager = tm.TrainingManager()
    manager.open_records(tmp_path / "records")
    for module in (packages, workspace_builds, data_locations):
        monkeypatch.setattr(module, "training_manager", manager)

    items = []
    for role, name in FILES.items():
        shutil.copyfile(FIXTURE / name, folders["picked"] / name)
        items.append(AcquireItem(role=role, method="server_file",
                                 path=folders["picked"] / name))
    kept = acquire(folders["a-sources"], items, job_id="sources-20261201-000000-abcdef",
                   policy=None)
    assert all(result.kept for result in kept), kept
    digests = {entry.role: entry.sha256 for entry in source_store.list_store(folders["a-sources"])}
    applied = _apply(root=folders["a-workspaces"], sources=folders["a-sources"],
                     transfer=folders["drive"])
    assert applied.apply.applied and not applied.apply.pending, applied
    started = start_build(BuildForm("fixture", digests, feature_dim=64, num_train=200,
                                    num_val=50, val_disease_fraction=0.2))
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", status
    workspace = folders["a-workspaces"] / "fixture"
    train_children(workspace, tasks=("disease",))
    yield {"folders": folders, "manager": manager, "digests": digests, "workspace": workspace,
           "tmp": tmp_path}
    for job in list(manager._last.values()):
        if job.process is not None and job.process.poll() is None:
            job.process.kill()
            job.process.wait(timeout=30)
        job.done.wait(30)


def _held(monkeypatch, tmp_path, kind):
    """The `kind` job's script run through `DRIVER`, held at its first copy."""
    import src.api.services.training_manager as tm

    row = tm.JOB_TYPES[kind]
    driver = tmp_path / f"held_{kind}.py"
    driver.write_text(DRIVER.format(repo=str(REPO), script=str(REPO / row.script)))
    ready, go = tmp_path / f"{kind}.ready", tmp_path / f"{kind}.go"
    monkeypatch.setenv("PKG_TEST_READY", str(ready))
    monkeypatch.setenv("PKG_TEST_GO", str(go))
    monkeypatch.setitem(tm.JOB_TYPES, kind, replace(row, script=str(driver)))
    return ready, go


def test_a_model_moves_between_servers_byte_for_byte(servers, monkeypatch, tmp_path):
    """§G.3 steps 1 to 6 (module docstring)."""
    from scripts.train_model import check_resume_parent, read_training_inputs
    from src.api.services import packages, server_lists
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.artifacts import GRAPH_ARTIFACTS
    from src.kg.package_format import read_import_records, read_manifest, workspace_paths
    from src.utils.checkpoint_io import read_checkpoint
    from src.utils.fingerprint import verify_training_record

    folders, manager = servers["folders"], servers["manager"]
    drive, workspace = folders["drive"], servers["workspace"]
    runs_a = {item.run: item for item in server_lists.list_checkpoints("fixture").items}
    child = next(item for item in runs_a.values() if item.task == "disease")
    checkpoints_a = {(item.run, item.filename): item.sha256
                     for item in server_lists.list_checkpoints("fixture").items}

    # 2. The export, a real child of the runner.
    form = packages.ExportForm("fixture", NAME, True, packages.ModelChoice("fixture", child.key))
    started = packages.start_export(form)
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", status
    assert status["progress"]["stage"] == "published"
    package = drive / NAME
    manifest = read_manifest(package)
    expected = {f"workspace/{path.split('/', 1)[1]}" for path in
                workspace_paths(build_record=True, fixture=False)}
    for run in sorted({run for run, _file in checkpoints_a}):
        run_dir = workspace / "runs" / "gatv2" / run
        expected |= {f"runs/gatv2/{run}/{p.relative_to(run_dir).as_posix()}"
                     for p in run_dir.rglob("*") if p.is_file() and (
                         p.suffix == ".pt" and p.parent.name == "checkpoints"
                         or p.parent.name == "logs")}
    expected |= {f"sources/{source_store.resolve(folders['a-sources'], role, digest).name}"
                 for role, digest in servers["digests"].items()}
    assert {member.path for member in manifest.members} == expected
    on_drive = _files(package)
    for member in manifest.members:
        assert on_drive[member.path] == member.sha256
        top, rest = member.path.split("/", 1)
        source = (workspace / rest if top == "workspace" else workspace / member.path
                  if top == "runs" else source_store.resolve(
                      folders["a-sources"], next(s.role for s in manifest.sources
                                                 if s.filename == rest), next(
                          s.sha256 for s in manifest.sources if s.filename == rest)))
        assert _files(source.parent)[source.name] == member.sha256, member.path
    assert [(item.name, item.state) for item in server_lists.list_packages().items] == [
        (NAME, "complete")]
    assert not (drive / ".incoming").exists()

    # 3. Server B: its own folders, saved and applied.
    applied = _apply(root=folders["b-workspaces"], sources=folders["b-sources"])
    assert applied.apply.applied and not applied.apply.pending, applied
    preview = packages.preview_import(NAME)
    assert (preview.into, preview.suggested, preview.suggested_taken) == (None, "fixture", False)
    assert sorted(state for _layout, _run, state in preview.runs) == ["new", "new"]
    assert [state for _role, state in preview.sources] == ["to_add"] * 4
    form = packages.ImportForm(NAME, preview.item.manifest_sha256, "fixture", None)
    started = packages.start_import(form)
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", status
    imported = folders["b-workspaces"] / "fixture"
    on_a, on_b = _files(workspace), _files(imported)
    for path in expected:
        top, rest = path.split("/", 1)
        if top == "workspace":
            assert on_b[rest] == on_a[rest], rest
        elif top == "runs":
            assert on_b[path] == on_a[path], path
    (item,) = server_lists.list_workspaces().items
    assert item.dataset_fingerprint == manifest.fingerprint == on_a["split_manifest.json"]
    assert item.trainable and item.imported["package"] == NAME
    listed_b = server_lists.list_checkpoints("fixture").items
    assert {(i.run, i.filename): i.sha256 for i in listed_b} == checkpoints_a
    assert all(i.trained_on_this_dataset is True for i in listed_b)
    family = server_lists.list_family("fixture").items
    under = {row.item.run: row for row in family if row.item.filename == "last.pt"}
    assert under[child.run].depth == 1 and under[child.run].parent.startswith(
        f"gatv2/{child.parent_run}/")
    for role, digest in servers["digests"].items():
        entry = source_store.resolve_entry(folders["b-sources"], role, digest)
        receipt = entry.receipts[-1]
        assert receipt.method == "server_file" and receipt.job_id == started["job_id"]
        assert source_store.is_package_locator(receipt.locator)
        assert receipt.locator == f"{NAME}/sources/{entry.path.name}"
    bound, _cohorts, _digests, _record = verify_workspace(imported)
    current = {role: bound[role] for role in GRAPH_ARTIFACTS}
    current["split_manifest"] = manifest.fingerprint
    # Continue's parent check, with the inputs a run of its stage reads (a base:
    # the graph alone, README §3; a task model: the cohorts too).
    inputs = {"base": read_training_inputs(imported, with_samples=False),
              "task": read_training_inputs(imported)}
    for listed in listed_b:
        path = imported / "runs" / listed.architecture / listed.run / "checkpoints" / \
            listed.filename
        read = read_checkpoint(path, map_location="cpu", weights_only=True, within=imported,
                               expected_sha256=listed.sha256)
        verify_training_record(read.checkpoint, current, sorted(current),
                               recorded_by=listed.filename, compared_with="B's workspace")
        if listed.filename == "last.pt":
            check_resume_parent(read.checkpoint,
                                inputs["base" if listed.learning_stage == "base" else "task"],
                                recorded_by=f"{listed.run}/{listed.filename}")
    (record,) = read_import_records(imported)
    assert record["workspace"] == "new" and record["job_id"] == started["job_id"]
    assert _hidden(folders["b-workspaces"], folders["b-sources"]) == []

    # 4. Everything in it is here already: said, and the start refused.
    again = packages.preview_import(NAME)
    assert again.into == "fixture" and again.nothing_to_add is True
    reuse = packages.ImportForm(NAME, again.item.manifest_sha256, None, "fixture")
    refused = packages.start_import(reuse)
    assert not refused["success"] and refused["problems"] == {
        packages.HERE: packages.EVERYTHING_HERE}

    # 5. One flipped byte in the drive's kg.json: the import adds nothing.
    other = {name: tmp_path / f"c-{name}" for name in ("workspaces", "sources")}
    for folder in other.values():
        folder.mkdir()
    assert _apply(root=other["workspaces"], sources=other["sources"]).apply.applied
    flipped = Path(shutil.copytree(package, drive / "flipped"))
    kg = flipped / "workspace" / "kg.json"
    data = bytearray(kg.read_bytes())
    data[len(data) // 2] ^= 1
    kg.write_bytes(bytes(data))
    preview = packages.preview_import("flipped")
    assert preview.item.state == "complete"  # the stats agree: only the copy's digest tells
    started = packages.start_import(packages.ImportForm(
        "flipped", preview.item.manifest_sha256, "fixture", None))
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "failed", status
    log = "\n".join(manager.get_log(packages.IMPORT_KIND, job_id=started["job_id"])["lines"])
    assert "workspace/kg.json does not match the package" in log, log
    assert os.listdir(other["workspaces"]) == [] and os.listdir(other["sources"]) == []

    # 6. A cancel held in the copy: nothing is added, and the owned paths go.
    ready, _go = _held(monkeypatch, tmp_path, packages.IMPORT_KIND)
    started = packages.start_import(packages.ImportForm(
        NAME, packages.preview_import(NAME).item.manifest_sha256, "fixture", None))
    assert started["success"], started
    _until(ready)
    job_id = started["job_id"]
    owned = [other["workspaces"].resolve() / f".build-{job_id}",
             other["sources"].resolve() / ".incoming" / job_id]
    assert owned[0].is_dir(), "the held import has no staging"
    assert manager.cancel_job(started["job_id"])["status"] in ("stopping", "cancelled")
    status = _wait(manager, started["job_id"])
    assert status["status"] == "cancelled", status
    assert not any(os.path.lexists(path) for path in owned), owned
    assert os.listdir(other["workspaces"]) == [] and os.listdir(other["sources"]) == []


def test_an_apply_of_the_transfer_folder_waits_while_an_export_writes_to_it(servers,
                                                                           monkeypatch,
                                                                           tmp_path):
    """§G.3 step 7, D.5: the transfer folder's Apply gate is the data slot; an
    Apply landing while an export runs waits, named by the job's noun, and the
    export finishes where it started."""
    from src.api.services import packages, server_lists
    from src.config.deployment_settings import KEY_TRANSFER_DIR

    folders, manager = servers["folders"], servers["manager"]
    child = next(item for item in server_lists.list_checkpoints("fixture").items
                 if item.task == "disease")
    ready, go = _held(monkeypatch, tmp_path, packages.EXPORT_KIND)
    started = packages.start_export(packages.ExportForm(
        "fixture", NAME, False, packages.ModelChoice("fixture", child.key)))
    assert started["success"], started
    _until(ready)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    waiting = _apply(transfer=elsewhere)

    assert waiting.save.saved and waiting.apply.pending and not waiting.apply.applied, waiting
    assert waiting.apply.pending_reasons[KEY_TRANSFER_DIR].startswith(
        "a package export is running")
    go.write_text("go")
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", status
    assert sorted(os.listdir(folders["drive"])) == [NAME] and os.listdir(elsewhere) == []
