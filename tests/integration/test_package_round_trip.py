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

**Models' two boxes** (SPEC I.8's round trip, lane Q5,
`test_both_boxes_carry_the_lineage_and_the_test_results_through_the_runner`):
A measures its disease child with the real measurement and registers it; its
export carries the test results, and B, its results registry set and the
import's box ticked, adds them byte for byte, each marked as measured on
another server on every reader (the results rows, the Test page's run listing,
the records' description, the loaded-model route) and registered beside B's
file as on A; the child exported again with its ancestors left out reads its
base grey in a fresh B's family view and in no listing; the carried base
deleted from B reads grey with ``carried`` true; one flipped byte in a result
adds nothing anywhere; and an import with no registry set, or with the box
unticked, adds the model and says the test results were not added.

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
            "transfer": ds.KEY_TRANSFER_DIR, "registry": ds.KEY_REGISTRY}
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


def _server(tmp_path, name, *, registry=True):
    """A server's own empty folders, saved and applied (Settings › Data
    locations): workspaces, source files and, with `registry`, its results
    registry; without, none is set (the saved one cleared)."""
    from src.api.services import data_locations
    from src.config import deployment_settings as ds

    folders = {key: tmp_path / f"{name}-{key}" for key in ("root", "sources", "registry")}
    if not registry:
        folders.pop("registry")
    for folder in folders.values():
        folder.mkdir()
    applied = _apply(**folders)
    assert applied.apply.applied and not applied.apply.pending, applied
    if not registry:
        cleared = data_locations.save_and_apply({ds.KEY_REGISTRY: None})
        assert cleared.apply.applied, cleared
    return folders


def _job(manager, started) -> dict:
    assert started["success"], started
    return _wait(manager, started["job_id"])


def test_both_boxes_carry_the_lineage_and_the_test_results_through_the_runner(
        servers, monkeypatch, tmp_path):
    """SPEC I.8's round trip (lane Q5), steps 1 to 6 (module docstring)."""
    from src.api.routes.evaluations import _recorded_results
    from src.api.services import packages, results, server_lists
    from src.api.services.record_states import CohortVersions, contest_states, key_text
    from src.evaluation.package_results import NO_REGISTRY
    from src.evaluation.report_store import IMPORTED_FILE
    from src.evaluation.sidecar import LEDGER_FILENAME, read_ledger, record_key
    from src.kg.package_format import read_manifest
    from src.utils.checkpoint_io import read_checkpoint
    from tests.fixtures.package_world import LABEL, World, kept_reports, measure, sha

    folders, manager = servers["folders"], servers["manager"]
    drive, workspace = folders["drive"], servers["workspace"]
    items = {(item.run, item.filename): item
             for item in server_lists.list_checkpoints("fixture").items}
    child = next(item for item in items.values() if item.task == "disease"
                 and item.filename == "last.pt")
    base_run = child.parent_run
    home = tmp_path / "a-home"
    home.mkdir()

    # 1. On A, the disease child measured on a cohort of the graph's own cases by the real
    #    measurement, and registered; A's registry saved and applied.
    world = measure(World(home, folders["a-workspaces"], workspace, folders["a-sources"],
                          servers["digests"], sha(workspace / "split_manifest.json"),
                          {"base": base_run, "disease": child.run}))
    assert _apply(registry=world.registry).apply.applied
    ((run_id, kept_a),) = kept_reports(world).items()
    ledger_a, _ = read_ledger(workspace / "runs" / "gatv2" / child.run / "checkpoints"
                              / LEDGER_FILENAME)
    assert any(record.get("run_id") == run_id for record in ledger_a["records"])

    # 2. Exported with both boxes ticked; imported into B, its registry set, the box ticked.
    form = packages.ExportForm("fixture", NAME, True, packages.ModelChoice("fixture", child.key),
                               include_results=True)
    status = _job(manager, packages.start_export(form))
    assert status["status"] == "completed", status
    package = drive / NAME
    manifest = read_manifest(package)
    assert manifest.lineage == () and [(r.label, r.run_id) for r in manifest.results.reports] \
        == [(LABEL, run_id)]
    b = _server(tmp_path, "q5-b")
    preview = packages.preview_import(NAME)
    assert preview.results == ((LABEL, run_id, "to_add"),) and preview.results_cause is None
    started = packages.start_import(packages.ImportForm(
        NAME, preview.item.manifest_sha256, "fixture", None, include_results=True))
    status = _job(manager, started)
    assert status["status"] == "completed", status
    assert status["progress"]["items"][f"results:{LABEL}"]["counts"]["added"] == 1
    kept_b = b["registry"] / "versions" / LABEL / "reports" / run_id
    assert _files(kept_b) == {**_files(kept_a), IMPORTED_FILE: _files(kept_b)[IMPORTED_FILE]}
    version_a = {path: digest for path, digest in _files(kept_a.parents[1]).items()
                 if not path.startswith(("reports/", "usage"))}
    version_b = {path: digest for path, digest in _files(kept_b.parents[1]).items()
                 if not path.startswith(("reports/", "usage"))}
    assert version_b == version_a and version_a
    assert not (b["registry"] / ".incoming").exists()

    rows = {row["run_id"]: row for row in results.query(results.deployment_sources())
            if row["result"] != "unreadable"}
    assert (rows[run_id]["measured"], rows[run_id]["imported"]["package"]) == (
        "another_server", NAME)
    (version,) = server_lists.list_cohort_versions(
        report_state=server_lists.stored_report_state).items
    (listed,) = version.reports
    assert (listed.run_id, listed.measured["where"], listed.measured["package"]) == (
        run_id, "another_server", NAME)
    checkpoint_b = b["root"] / "fixture" / "runs" / "gatv2" / child.run / "checkpoints" / \
        "last.pt"
    ledger_b, _ = read_ledger(checkpoint_b.parent / LEDGER_FILENAME)
    (record,) = [r for r in ledger_b["records"] if r.get("run_id") == run_id]
    (record_a,) = [r for r in ledger_a["records"] if r.get("run_id") == run_id]
    assert record["source_artifact_digest"] == record_a["source_artifact_digest"] == \
        sha(kept_b / "report.json")
    described = contest_states([record], CohortVersions.listed())[key_text(record_key(record))]
    assert described["measured"][run_id]["where"] == "another_server"
    read = read_checkpoint(checkpoint_b, map_location="cpu", weights_only=True).identity
    (view,) = _recorded_results(read).records
    assert (view.where_measured.where, view.where_measured.package) == ("another_server", NAME)

    # 3. The child exported again from A with its ancestors left out, into a fresh B: its
    #    base reads grey, the child lit; no listing holds the base.
    _apply(root=folders["a-workspaces"], sources=folders["a-sources"],
           registry=world.registry)
    alone = packages.ExportForm("fixture", "fixture-alone-20261202", True,
                                packages.ModelChoice("fixture", child.key),
                                include_ancestors=False)
    status = _job(manager, packages.start_export(alone))
    assert status["status"] == "completed", status
    alone_manifest = read_manifest(drive / "fixture-alone-20261202")
    assert [generation.run for generation in alone_manifest.lineage] == [base_run]
    _server(tmp_path, "q5-b2", registry=False)
    preview = packages.preview_import("fixture-alone-20261202")
    assert preview.lineage_grey == 1
    status = _job(manager, packages.start_import(packages.ImportForm(
        "fixture-alone-20261202", preview.item.manifest_sha256, "fixture", None)))
    assert status["status"] == "completed", status
    rows = server_lists.list_family("fixture").items
    assert {row.item.run for row in rows} == {child.run}
    # The grey base is A's base, byte for byte (review Q5-RB-4): its files'
    # digests, the file the child names among them, how many files it held,
    # its dataset, and the package that stated it.
    base_a = [item for item in items.values() if item.run == base_run]
    on_chain = next(item for item in base_a if item.sha256 == child.parent_sha256)
    for row in rows:  # each of the child's files, lit, under its grey base
        assert (row.parent_state, row.depth) == ("recorded", 0)
        assert [(g["run"], g["carried"]) for g in row.lineage] == [(base_run, False)]
        (grey,) = row.lineage
        assert {c["sha256"] for c in grey["checkpoints"]} == {item.sha256 for item in base_a}
        assert child.parent_sha256 in {c["sha256"] for c in grey["checkpoints"]}
        assert (grey["files"], grey["dataset_fingerprint"], grey["package"]) == (
            len(base_a), on_chain.dataset_fingerprint, "fixture-alone-20261202")
        assert grey["dataset_fingerprint"] == alone_manifest.fingerprint
    # B2's child is A's, byte for byte, on A's dataset.
    assert {(item.run, item.filename): item.sha256
            for item in server_lists.list_checkpoints("fixture").items} == {
        key: item.sha256 for key, item in items.items() if item.run == child.run}
    assert server_lists.list_workspaces().items[0].dataset_fingerprint == \
        alone_manifest.fingerprint
    assert {item.run for item in server_lists.list_checkpoints("fixture").items} == {child.run}
    assert [run for run, _files_ in server_lists.listed_runs("fixture")] == [
        f"gatv2/{child.run}"]

    # 4. The carried base deleted from the first B: grey, with carried true.
    _apply(root=b["root"], sources=b["sources"], registry=b["registry"])
    shutil.rmtree(b["root"] / "fixture" / "runs" / "gatv2" / base_run)
    rows = server_lists.list_family("fixture").items
    assert rows and {row.item.run for row in rows} == {child.run}
    for row in rows:
        assert row.parent_state == "recorded"
        assert [(g["run"], g["carried"]) for g in row.lineage] == [(base_run, True)]

    # 5. One flipped byte in a result member: the whole import fails, nothing is added,
    #    and the registry holds no staging.
    flipped = Path(shutil.copytree(package, drive / "flipped-results"))
    report = flipped / "results" / LABEL / run_id / "report.json"
    data = bytearray(report.read_bytes())
    data[len(data) // 2] ^= 1
    report.write_bytes(bytes(data))
    c = _server(tmp_path, "q5-c")
    preview = packages.preview_import("flipped-results")
    started = packages.start_import(packages.ImportForm(
        "flipped-results", preview.item.manifest_sha256, "fixture", None, include_results=True))
    status = _job(manager, started)
    assert status["status"] == "failed", status
    log = "\n".join(manager.get_log(packages.IMPORT_KIND, job_id=started["job_id"])["lines"])
    assert f"results/{LABEL}/{run_id}/report.json does not match the package" in log, log
    assert all(os.listdir(folder) == [] for folder in c.values()), c

    # 6. No registry set, and the box unticked: the model is added, its test results not.
    d = _server(tmp_path, "q5-d", registry=False)
    preview = packages.preview_import(NAME)
    assert preview.results_cause == packages.NO_REGISTRY_HERE
    status = _job(manager, packages.start_import(packages.ImportForm(
        NAME, preview.item.manifest_sha256, "fixture", None, include_results=True)))
    assert status["status"] == "completed", status
    assert status["inputs"]["results_cause"] == packages.NO_REGISTRY_HERE
    assert status["progress"]["items"]["results"]["level"] == "not_added"
    assert status["progress"]["items"]["results"]["reason"] == NO_REGISTRY
    assert [item.run for item in server_lists.list_checkpoints("fixture").items if
            item.filename == "last.pt"] == [child.run, base_run]
    e = _server(tmp_path, "q5-e")
    status = _job(manager, packages.start_import(packages.ImportForm(
        NAME, packages.preview_import(NAME).item.manifest_sha256, "fixture", None)))
    assert status["status"] == "completed", status
    assert status["inputs"]["results_cause"] == packages.RESULTS_LEFT_OUT
    assert status["inputs"]["registry"] is None
    assert os.listdir(e["registry"]) == []
    assert (e["root"] / "fixture" / "runs" / "gatv2" / child.run).is_dir()
    assert d["root"] != e["root"]
