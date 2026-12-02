"""The package service: what an export or an import would do here, checked before it starts.

`docs/working/packages/SPEC.md` §B.1, §B.3, §B.4, §C.1 to §C.4, §D.2 to §D.4
and §G.1 (the package round, 2026-12-01; lane P4). `src.api.services.packages`
plans and checks a form against this server's lists (`plan_export`,
`check_export`, `preview_import`, `check_import`) and starts the job in the
runner's data slot from one reading of the settings (`start_export`,
`start_import`); a start refuses with the check's own words, field by field.

Server A is the production path's own (`tests/fixtures/package_world.py`: the
synthetic sources got into a store, a workspace built from them, a base with a
disease and a gene child); its packages are written by the real export. Server
B is folders of each test's own. Where a test needs no child, the runner's
start is recorded and answered without one (`_recorded`); the start through
the real runner and its child is `tests/integration/test_package_round_trip.py`.

Module: tests/unit/test_packages_service.py
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

from tests.fixtures.package_world import (  # noqa: E402
    LAYOUT,
    WORKSPACE,
    build_world,
    copy_world,
    export,
    run_dir,
    sha,
)

ENDED = ("completed", "failed", "cancelled", "interrupted")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Server A: a base, a disease and a gene child (the gene child derives
    the workspace's gene fixture)."""
    return build_world(tmp_path_factory.mktemp("server-a"), tasks=("disease", "gene"),
                       fixture=False)


@pytest.fixture(scope="module")
def made(world, tmp_path_factory):
    """A's packages, each written once by the real export: the disease child
    with its sources and the gene child without."""
    drive = tmp_path_factory.mktemp("made")
    return {"model": export(world, drive, name="fixture-disease-20261201", task="disease"),
            "gene": export(world, drive, name="fixture-gene-20261201", task="gene",
                           sources=False, job_id="package_export-20261201-000000-e1e1e1")}


@pytest.fixture
def manager(monkeypatch):
    """A runner of the test's own behind the service."""
    import src.api.services.packages as packages
    import src.api.services.training_manager as tm

    runner = tm.TrainingManager()
    monkeypatch.setattr(packages, "training_manager", runner)
    yield runner
    for job in list(runner._last.values()):
        if job.process is not None and job.process.poll() is None:
            job.process.kill()
            job.process.wait(timeout=30)
        job.done.wait(30)


def _recorded(manager, monkeypatch):
    """Each `start_data_job` call, recorded and answered as started, no child run."""
    calls = []

    def start(kind, **kwargs):
        calls.append((kind, kwargs))
        return {"success": True, "job_id": kwargs["job_id"], "status": "running", "error": None}

    monkeypatch.setattr(manager, "start_data_job", start)
    return calls


def _serve(monkeypatch, *, root=None, sources=None, transfer=None):
    """The data locations in effect, by their variables (None: unset)."""
    for variable, value in (("SHEPHERD_WORKSPACES_ROOT", root),
                            ("SHEPHERD_SOURCES_DIR", sources),
                            ("SHEPHERD_TRANSFER_DIR", transfer)):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, str(value))


@pytest.fixture
def drive(tmp_path):
    folder = tmp_path / "drive"
    folder.mkdir()
    return folder


@pytest.fixture
def at_a(world, drive, monkeypatch):
    """Server A in effect, with an empty drive as its transfer folder."""
    _serve(monkeypatch, root=world.root, sources=world.sources, transfer=drive)
    return world


def _key(world, task, file="last.pt"):
    return f"{LAYOUT}/{world.runs[task]}/{file}"


def _form(world=None, *, name="fixture-disease-20261201", task="disease", sources=True,
          workspace=WORKSPACE, key=None):
    from src.api.services.packages import ExportForm, ModelChoice

    model = None
    if task is not None:
        model = ModelChoice(workspace, key or _key(world, task))
    return ExportForm(workspace=workspace, name=name, include_sources=sources, model=model)


def _refused_alike(start, form, problems):
    """`start(form)` refuses with `problems`, field by field, in the same
    words, and starts nothing (A14)."""
    started = start(form)
    assert started["success"] is False and started["job_id"] is None, started
    assert started["problems"] == problems
    assert started["error"] == " ".join(problems.values()) + " Nothing was started."


# =============================================================================
# Export
# =============================================================================
def test_an_export_plan_carries_the_model_its_ancestors_and_its_sources(at_a, manager):
    """B.1 step 1: the chosen child's run and its base's run, whole, every
    checkpoint and log of both counted, the workspace with its build record and
    fixture, the four source files the dataset record names, all kept; the
    default name says the workspace and the task (B.4)."""
    from src.api.services import packages
    from src.kg import source_store
    from src.kg.task_fixture import FIXTURE_DIR

    world = at_a
    plan = packages.plan_export(_form(world, name=""))

    assert plan.runs == ((LAYOUT, world.runs["base"]), (LAYOUT, world.runs["disease"]))
    files = [path for task in ("base", "disease")
             for path in (run_dir(world, task) / "checkpoints").glob("*.pt")]
    logs = [path for task in ("base", "disease")
            for path in (run_dir(world, task) / "logs").glob("*.json")]
    assert (plan.run_files, plan.log_files) == (len(files), len(logs)) and files and logs
    assert plan.run_bytes == sum(path.stat().st_size for path in files + logs)
    assert plan.fixture is True
    workspace = [world.workspace / name for name in (
        "split_manifest.json", "kg.json", "node_features.pt", "edge_indices.pt",
        "num_nodes.json", "train_samples.json", "val_samples.json", "kg.provenance.json",
        "workspace_build.json")] + list((world.workspace / FIXTURE_DIR).iterdir())
    assert plan.workspace_bytes == sum(path.stat().st_size for path in workspace)
    assert plan.sources == dict(world.digests) and plan.sources_cause is None
    assert plan.sources_bytes == sum(source_store.resolve(world.sources, role, digest).stat()
                                     .st_size for role, digest in world.digests.items())
    assert (plan.base_elsewhere, plan.live_run, plan.record_cause, plan.folder_cause) == (
        None, False, None, None)
    today = time.strftime("%Y%m%d", time.gmtime())
    assert plan.default_name == f"fixture-disease-{today}"
    assert packages.check_export(_form(world, name=plan.default_name), plan) == {}
    gene = packages.plan_export(_form(world, task="gene"))
    assert gene.runs == ((LAYOUT, world.runs["base"]), (LAYOUT, world.runs["gene"]))
    whole = packages.plan_export(_form(task=None))
    assert (whole.runs, whole.run_files, whole.run_bytes) == ((), 0, 0)
    assert whole.default_name == f"fixture-{today}"


def test_the_chain_stops_at_a_parent_in_another_workspace_and_names_it(world, tmp_path,
                                                                       monkeypatch, manager):
    """B.1 step 1, A.7: a parent run the workspace does not hold does not go;
    the workspace that holds it is said (E.7's "Its base is in workspace …")."""
    from src.api.services import packages

    mine = copy_world(world, tmp_path / "a")
    shutil.copytree(mine.workspace, mine.root / "other", symlinks=True)
    shutil.rmtree(run_dir(mine, "base"))
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)

    plan = packages.plan_export(_form(mine))

    assert plan.runs == ((LAYOUT, mine.runs["disease"]),)
    assert plan.base_elsewhere == "other"


def test_a_chain_deeper_than_one_parent_carries_every_ancestor(world, tmp_path, monkeypatch,
                                                                manager):
    """B.1 step 1 (review P4-R3): the parent's own parent is followed in turn. A branch of
    the disease child (its own child, trained for real with nothing changed) goes with the
    child and the base, ancestors first, every checkpoint and log of the three counted."""
    import sys

    from src.api.services import packages
    from tests.fixtures.package_world import REPO

    mine = copy_world(world, tmp_path / "a")
    branch = mine.workspace / "runs" / LAYOUT / "20261005-000000_disease_eeeeee"
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import train_model

    fields = {"data_dir": str(mine.workspace), "run_dir": str(branch),
              "learning_stage": "finetune", "task": "disease", "device": "cpu",
              "branch_from": str(run_dir(mine, "disease") / "checkpoints" / "last.pt")}
    train_model.train(train_model.TrainConfig(**fields), set(fields) - {"data_dir", "run_dir"})
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    form = _form(mine, name="deep", key=f"{LAYOUT}/{branch.name}/last.pt")

    plan = packages.plan_export(form)

    assert plan.runs == ((LAYOUT, mine.runs["base"]), (LAYOUT, mine.runs["disease"]),
                         (LAYOUT, branch.name))
    dirs = (run_dir(mine, "base"), run_dir(mine, "disease"), branch)
    files = [path for folder in dirs for path in (folder / "checkpoints").glob("*.pt")]
    logs = [path for folder in dirs for path in (folder / "logs").glob("*.json")]
    assert (plan.run_files, plan.log_files) == (len(files), len(logs))
    assert plan.run_bytes == sum(path.stat().st_size for path in files + logs)
    assert plan.base_elsewhere is None and packages.check_export(form, plan) == {}


@pytest.mark.parametrize("live", ["disease", "base"])
def test_a_run_being_trained_now_is_refused_whether_chosen_or_an_ancestor(
        at_a, manager, monkeypatch, live):
    """B.3: a run a training of this service writes now
    (`TrainingManager.writing_run_dirs`) goes nowhere, the chosen model's or an
    ancestor's: its last.pt and best-k files are replaced each epoch."""
    from src.api.services import packages

    world = at_a
    monkeypatch.setattr(manager, "writing_run_dirs", lambda: (run_dir(world, live).resolve(),))
    calls = _recorded(manager, monkeypatch)
    form = _form(world)

    problems = packages.check_export(form)

    assert problems == {packages.MODEL: packages.LIVE_RUN}
    _refused_alike(packages.start_export, form, problems)
    assert calls == []
    monkeypatch.setattr(manager, "writing_run_dirs",
                        lambda: (run_dir(world, "gene").resolve(),))
    assert packages.check_export(form) == {}


def test_check_export_says_each_problem_in_the_words_the_start_refuses_with(
        world, tmp_path, monkeypatch, manager):
    """B.1 step 2 (A14): each field's problem, and `start_export` refuses with
    the same words: A.5's for a name, a name taken in the transfer folder (by
    `casefold`), a model not listed, a file whose record is not a model's, a
    model trained on another dataset, the source files with no folder or not
    all kept, a transfer folder not set, not there now or not writable."""
    from src.api.services import packages
    from src.config import server_settings
    from src.kg.package_format import package_name_problem
    from tests.fixtures.registered_cohort import write_checkpoint_without_model_spec

    mine = copy_world(world, tmp_path / "a")
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "Fixture-Disease-20261201").mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    calls = _recorded(manager, monkeypatch)
    write_checkpoint_without_model_spec(run_dir(mine, "disease") / "checkpoints" / "x.pt",
                                        data_dir=mine.workspace)

    cases = [
        (_form(mine, name="con"), {packages.NAME: package_name_problem("con")}),
        (_form(mine, name="Demo"), {packages.NAME: package_name_problem("Demo")}),
        (_form(mine, name="demo."), {packages.NAME: "It ends in a dot."}),
        (_form(mine), {packages.NAME: "A package named fixture-disease-20261201 is in the "
                                      "transfer folder. Choose a new name."}),
        (_form(mine, name="ok", key="gatv2/nope/last.pt"),
         {packages.MODEL: "The model chosen is not listed in this workspace now."}),
        (_form(mine, name="ok", key=_key(mine, "disease", "x.pt")),
         {packages.MODEL: packages.NOT_A_MODEL}),
        (_form(mine, name="ok", workspace="nope"),
         {packages.WORKSPACE: "'nope' is not a workspace the server lists under "
                              f"{mine.root.resolve()}."}),
    ]
    for form, problems in cases:
        assert packages.check_export(form) == problems, form
        _refused_alike(packages.start_export, form, problems)

    # The source files: no folder, then one not kept.
    form = _form(mine, name="ok")
    _serve(monkeypatch, root=mine.root, transfer=drive)
    unset = server_settings.sources_directory().problem
    assert packages.check_export(form) == {packages.SOURCES: unset}
    assert packages.check_export(_form(mine, name="ok", sources=False)) == {}
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    shutil.rmtree(mine.sources / "hpo")
    problems = {packages.SOURCES: "Not all 4 are kept here: HPO."}
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)

    # The transfer folder: not set, not there now, not writable.
    form = _form(mine, name="ok", sources=False)
    _serve(monkeypatch, root=mine.root, sources=mine.sources)
    problems = {packages.TRANSFER: server_settings.TRANSFER_DIR_NOT_SET}
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=tmp_path / "unplugged")
    # The setting's own neutral words, the one source (review P2R-1).
    problems = {packages.TRANSFER: server_settings.TRANSFER_DIR_NOT_THERE}
    assert problems[packages.TRANSFER].startswith("The transfer folder is not there now, so")
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    real = os.access
    monkeypatch.setattr(os, "access", lambda path, mode, **kw: (
        False if Path(path) == drive.resolve() else real(path, mode, **kw)))
    problems = {packages.TRANSFER: packages.NOT_WRITABLE}
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)
    monkeypatch.setattr(os, "access", real)

    # A model trained on another dataset than the workspace's now.
    manifest = mine.workspace / "split_manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert packages.check_export(form)[packages.MODEL] == packages.OTHER_DATASET
    assert calls == []


def test_the_room_a_package_needs_is_its_bytes_and_its_margin(at_a, manager, monkeypatch):
    """D.3: free ≥ the package (with its sources when they go) and 64 MB on a
    drive, and `MIN_FREE_BYTES` on the server's own disk; the start refuses
    with the same words."""
    from src.api.services import packages
    from src.kg.workspace_build import MIN_FREE_BYTES
    from src.utils.file_modes import size_words

    world = at_a
    form = _form(world)
    plan = packages.plan_export(form)
    size = plan.workspace_bytes + plan.run_bytes + plan.sources_bytes
    # Review P4-R5: the plan's total is the package the form makes, the source files with it
    # when they go, and its need adds the margin: the one need a form's line and the check say.
    # Review NF-1: the form's choice is passed in, so either choice's plan gives the same.
    without = packages.plan_export(_form(world, sources=False))
    for made in (plan, without):
        assert made.sources_bytes > 0 and made.total_bytes(True) == size
        assert made.need_bytes(True) == size + made.margin()
        assert made.total_bytes(False) == size - made.sources_bytes
        assert made.need_bytes(False) == made.total_bytes(False) + made.margin()
    real = shutil.disk_usage

    for own, margin in ((False, packages.DRIVE_MARGIN), (True, MIN_FREE_BYTES)):
        monkeypatch.setattr(packages, "own_disk", lambda folder, root, own=own: own)
        for free, fits in ((size + margin, True), (size + margin - 1, False)):
            monkeypatch.setattr(packages.shutil, "disk_usage", lambda path, free=free: (
                real(path)._replace(free=free)))
            problems = packages.check_export(form)
            if fits:
                assert problems == {}, (own, free)
                continue
            assert problems == {packages.SPACE: f"Needs {size_words(size + margin)} free there, "
                                                 f"{size_words(free)} is free."}, own
            _refused_alike(packages.start_export, form, problems)
    no_sources = _form(world, sources=False)
    monkeypatch.setattr(packages.shutil, "disk_usage", lambda path: real(path)._replace(
        free=size - plan.sources_bytes + MIN_FREE_BYTES))
    assert packages.check_export(no_sources) == {}


def test_a_plan_made_for_either_sources_choice_gives_the_form_s_need(at_a, manager,
                                                                     monkeypatch):
    """D.3 (review NF-1, 2026-12-02): the form's sources choice is the need's one input. A
    plan made without the source files, reused for a form that sends them, needs what a fresh
    plan needs, so the check refuses as the start (which plans again) does; a plan made with
    them, reused for a form that does not send them, refuses nothing."""
    from src.api.services import packages
    from src.utils.file_modes import size_words

    world = at_a
    with_sources, without = _form(world), _form(world, sources=False)
    sizes = packages.plan_export(with_sources)
    assert sizes.sources_bytes > 0
    free = sizes.workspace_bytes + sizes.run_bytes + packages.DRIVE_MARGIN
    real = shutil.disk_usage
    monkeypatch.setattr(packages, "own_disk", lambda folder, root: False)
    monkeypatch.setattr(packages.shutil, "disk_usage",
                        lambda path: real(path)._replace(free=free))
    plan_without, plan_with = packages.plan_export(without), packages.plan_export(with_sources)
    assert plan_without.folder.free_bytes == free == plan_with.folder.free_bytes

    problems = {packages.SPACE: f"Needs {size_words(free + sizes.sources_bytes)} free there, "
                                f"{size_words(free)} is free."}
    assert packages.check_export(with_sources, plan_without) == problems
    assert packages.check_export(with_sources) == problems
    _refused_alike(packages.start_export, with_sources, problems)
    assert packages.check_export(without, plan_with) == {} == packages.check_export(without)


def test_an_export_starts_with_plain_inputs_and_owns_only_its_staging(at_a, drive, manager,
                                                                      monkeypatch):
    """B.1 steps 4 and 5: the child's command line names everything it reads
    by path, resolved once; the record keeps the form as plain data, which
    Export again refills the form from; the one owned path is the job's
    staging on the drive, which passes the runner's removal rule."""
    from src.api.services import packages
    from src.api.services.training_manager import _owned_path_problem

    world = at_a
    calls = _recorded(manager, monkeypatch)
    form = _form(world)

    started = packages.start_export(form)

    assert started["success"], started
    ((kind, call),) = calls
    job_id, args, inputs = call["job_id"], call["args"], call["inputs"]
    assert kind == packages.EXPORT_KIND and job_id == started["job_id"]
    flags = {}
    for flag, value in zip(args[::2], args[1::2], strict=True):
        flags.setdefault(flag, []).append(value)
    assert flags == {
        "--transfer-dir": [str(drive.resolve())], "--device": [str(os.stat(drive).st_dev)],
        "--name": [form.name], "--contents": ["model"],
        "--workspace-dir": [str(world.workspace.resolve())], "--workspace-name": [WORKSPACE],
        "--fingerprint": [world.fingerprint],
        "--run": [f"{LAYOUT}/{world.runs['base']}", f"{LAYOUT}/{world.runs['disease']}"],
        "--model": [f"{_key(world, 'disease')}="
                    f"{sha(run_dir(world, 'disease') / 'checkpoints' / 'last.pt')}"],
        "--sources-dir": [str(world.sources.resolve())],
        "--source": [f"{role}={world.digests[role]}" for role in
                     ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")],
    }
    assert set(inputs) == {"workspace", "package", "contents", "model", "runs",
                           "include_sources", "sources", "transfer_dir", "device"}
    assert json.loads(json.dumps(inputs, allow_nan=False)) == inputs
    assert packages.ExportForm.from_inputs(inputs) == form
    assert call["owned_paths"] == [drive.resolve() / ".incoming" / job_id]
    for path in call["owned_paths"]:
        assert _owned_path_problem(path, job_id, inputs) is None
    whole = _form(task=None, sources=False, name="whole")
    assert packages.start_export(whole)["success"]
    assert packages.ExportForm.from_inputs(calls[-1][1]["inputs"]) == whole
    assert "--run" not in calls[-1][1]["args"] and "--model" not in calls[-1][1]["args"]


def test_an_export_start_sweeps_what_ended_exports_left_on_the_drive(at_a, drive, manager,
                                                                     monkeypatch, tmp_path):
    """B.1 step 3, C.5: an ended export's staging left on a drive pulled while
    it ran is removed before the next export is planned (so its room counts
    for the next), by the runner's one rule; a job still open keeps its."""
    import src.api.services.training_manager as tm
    from src.api.services import packages

    records = tmp_path / "records"
    manager.open_records(records)
    _recorded(manager, monkeypatch)

    def left(status):
        job_id = manager.new_job_id(packages.EXPORT_KIND)
        path = drive.resolve() / ".incoming" / job_id
        path.mkdir(parents=True)
        (path / "kg.json").write_bytes(b"half")
        tm._write_record(tm._record_path(records, job_id), {
            "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": packages.EXPORT_KIND,
            "resource": tm.DATA, "owner_pid": os.getpid(),
            "owner_identity": tm._process_identity(os.getpid()), "pid": None,
            "started": "2026-12-01T00:00:00Z", "inputs": {}, "status": status,
            "owned_paths": [str(path)]})
        time.sleep(1.1)  # job ids carry the second they were made
        return path

    ended, running = left("failed"), left("running")

    assert packages.start_export(_form(at_a))["success"]
    assert not ended.exists() and running.exists()


def test_an_apply_landing_while_an_export_is_resolved_has_it_resolved_again(
        world, tmp_path, monkeypatch, manager):
    """B.1 (DS-R2): an Apply of the transfer folder landing between two of
    the start's reads is answered "applied" (nothing held the data slot), and
    the export that starts takes the folder applied, every path of it: it
    records it, owns its staging there and writes its package there."""
    from src.api.services import data_locations, packages, server_lists
    from src.config.deployment_settings import (
        KEY_SOURCES_DIR,
        KEY_TRANSFER_DIR,
        KEY_WORKSPACES_ROOT,
    )

    _serve(monkeypatch)
    monkeypatch.setattr(data_locations, "training_manager", manager)
    first, second = tmp_path / "drive-a", tmp_path / "drive-b"
    first.mkdir()
    second.mkdir()
    done = data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(world.root),
                                          KEY_SOURCES_DIR: str(world.sources),
                                          KEY_TRANSFER_DIR: str(first)})
    assert done.apply.applied and not done.apply.pending, done
    answers = []
    real = server_lists.resolve_workspace

    def resolving(name, *, environ=None):
        if not answers:
            box = {}
            thread = threading.Thread(target=lambda: box.update(
                outcome=data_locations.save_and_apply({KEY_TRANSFER_DIR: str(second)})))
            thread.start()
            thread.join(60)
            answers.append(box["outcome"])
        return real(name, environ=environ)

    monkeypatch.setattr(server_lists, "resolve_workspace", resolving)
    starts = []
    start = manager.start_data_job
    monkeypatch.setattr(manager, "start_data_job",
                        lambda kind, **kwargs: starts.append(kwargs) or start(kind, **kwargs))

    started = packages.start_export(_form(world, sources=False))

    assert started["success"], started
    (answer,) = answers
    assert answer.apply.applied and not answer.apply.pending, answer
    assert len(starts) == 2  # the first, resolved from the reading an Apply replaced, refused
    inputs = starts[-1]["inputs"]
    assert inputs["transfer_dir"] == str(second.resolve())
    assert starts[-1]["owned_paths"] == [second.resolve() / ".incoming" / started["job_id"]]
    deadline = time.monotonic() + 120
    while (status := manager.job_status(started["job_id"]))["status"] not in ENDED:
        assert time.monotonic() < deadline, status
        time.sleep(0.1)
    assert status["status"] == "completed", status
    assert sorted(os.listdir(second)) == ["fixture-disease-20261201"]
    assert os.listdir(first) == []


def test_default_package_name():
    """B.4: lowercase; a character outside ``[a-z0-9_.-]`` becomes ``-``; the
    workspace part cut so the whole stays within 64 characters; ``-2`` and on
    while the folder holds the name, compared by `casefold`."""
    from src.api.services.packages import default_package_name
    from src.kg.package_format import package_name_problem

    day = date(2026, 12, 1)
    assert default_package_name("demo", None, (), day) == "demo-20261201"
    assert default_package_name("demo", "disease", (), day) == "demo-disease-20261201"
    assert default_package_name("demo", "base", (), day) == "demo-base-20261201"
    assert default_package_name("My WS+1", "patients_like_me", (), day) == (
        "my-ws-1-patients_like_me-20261201")
    long = "w" * 70
    name = default_package_name(long, "disease", (), day)
    assert len(name) == 64 and name.endswith("-disease-20261201")
    assert default_package_name("a." + "b" * 62, None, (), day) == (
        "a." + "b" * 53 + "-20261201")
    cut = default_package_name("ab" + "-" * 60 + "c", None, (), day)  # cut at its separators
    assert cut == "ab-20261201" and package_name_problem(cut) is None
    taken = {"DEMO-20261201", "demo-20261201-2"}
    assert default_package_name("demo", None, taken, day) == "demo-20261201-3"
    crowded: set = set()
    for _ in range(5):
        crowded.add(default_package_name("w" * 70, None, crowded, day))
    named = max(crowded, key=lambda name: name.rsplit("-", 1)[-1])
    assert len(crowded) == 5 and named == "w" * 53 + "-20261201-5"
    assert all(len(name) <= 64 for name in crowded)
    every = {"x-20261201"} | {f"x-20261201-{n}" for n in range(2, 100)}
    assert default_package_name("x", None, every, day) == "x-20261201-99"
    for name in ("demo-20261201", "my-ws-1-patients_like_me-20261201", cut, named):
        assert package_name_problem(name) is None, name


def test_folder_facts_says_the_server_s_own_disk_by_device(drive, monkeypatch, tmp_path):
    """D.2: a transfer folder is on the server's own disk when it is on the
    device of ``/`` or of the workspaces root in effect; a drive is neither.
    The device, free space and access are the folder's own."""
    import src.evaluation.package_transfer as transfer
    from src.api.services import packages

    root = tmp_path / "workspaces"
    root.mkdir()
    _serve(monkeypatch, root=root, transfer=drive)
    real = os.stat
    device = real(drive).st_dev

    def stat(devices):
        def faked(path, *args, **kwargs):
            info = real(path, *args, **kwargs)
            for where, number in devices.items():
                if os.path.realpath(path) == os.path.realpath(where):
                    values = list(info)
                    values[2] = number  # st_dev
                    return os.stat_result(values)
            return info
        return faked

    monkeypatch.setattr(transfer.os, "stat", stat({"/": device + 1, root: device + 2}))
    facts = packages.folder_facts(drive)
    assert (facts.device, facts.own_disk, facts.writable) == (device, False, True)
    assert facts.free_bytes > 0
    monkeypatch.setattr(transfer.os, "stat", stat({"/": device, root: device + 2}))
    assert packages.folder_facts(drive).own_disk is True
    monkeypatch.setattr(transfer.os, "stat", stat({"/": device + 1, root: device}))
    assert packages.folder_facts(drive).own_disk is True
    _serve(monkeypatch, transfer=drive)
    monkeypatch.setattr(transfer.os, "stat", stat({"/": device + 1}))
    assert packages.folder_facts(drive).own_disk is False


# =============================================================================
# Import
# =============================================================================
@pytest.fixture
def b(tmp_path, monkeypatch, drive):
    """Server B: an empty workspaces root and source files folder in effect,
    with the drive as its transfer folder."""
    root, sources = tmp_path / "b" / "workspaces", tmp_path / "b" / "sources"
    root.mkdir(parents=True)
    sources.mkdir()
    _serve(monkeypatch, root=root, sources=sources, transfer=drive)
    return root, sources


def _on(drive, package):
    return Path(shutil.copytree(package, drive / package.name, symlinks=True))


def _same_dataset(world, root, name="here"):
    """A's workspace copied into B as `name`, without its runs."""
    return Path(shutil.copytree(world.workspace, root / name, symlinks=True,
                                ignore=shutil.ignore_patterns("runs")))


def test_a_package_new_to_this_server_goes_into_a_new_workspace_under_its_name(
        world, made, drive, b, manager):
    """C.2: no workspace holds its dataset, its workspace name is free: it is
    offered under that name; every run is new; its fixture and its four
    sources go; the bytes to copy are its workspace's and its runs'."""
    from src.api.services import packages
    from src.kg.package_format import read_manifest

    package = _on(drive, made["model"])
    manifest = read_manifest(package)

    preview = packages.preview_import(package.name)

    assert (preview.item.name, preview.item.state) == (package.name, "complete")
    assert (preview.same_as, preview.into, preview.suggested, preview.suggested_taken) == (
        (), None, WORKSPACE, False)
    assert preview.runs == ((LAYOUT, world.runs["base"], "new"),
                            (LAYOUT, world.runs["disease"], "new"))
    assert preview.fixture == "added"
    assert preview.sources == tuple((role, "to_add") for role in
                                    ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype"))
    assert preview.need_bytes == sum(m.size for m in manifest.members
                                     if not m.path.startswith("sources/"))
    assert preview.nothing_to_add is False and preview.free_bytes > 0
    form = packages.ImportForm(package.name, manifest.sha256, WORKSPACE, None)
    assert packages.check_import(form, preview) == {}


def test_a_name_taken_by_another_dataset_asks_for_a_new_one(world, made, drive, b, manager):
    """C.2, C.4: a workspace of the package's name holds another dataset: the
    suggestion is taken, and that name is refused, as is one that is not a
    workspace name or names something else in the folder."""
    from src.api.services import packages
    from src.api.services.workspace_builds import NAME_RULE

    root, _sources = b
    (root / WORKSPACE).mkdir()
    (root / "a-file").write_text("not a workspace")
    package = _on(drive, made["model"])
    preview = packages.preview_import(package.name)
    sha256 = preview.item.manifest_sha256

    assert (preview.into, preview.suggested, preview.suggested_taken) == (None, WORKSPACE, True)
    for name, words in (
            (WORKSPACE, f"A workspace named {WORKSPACE} holds another dataset here. Choose a new "
                        "name."),
            ("a-file", "Something named a-file is in the workspaces folder already. Choose a "
                       "new name."),
            ("Bad Name", f"'Bad Name' is not a workspace name. {NAME_RULE}"),
            ("", f"'' is not a workspace name. {NAME_RULE}")):
        form = packages.ImportForm(package.name, sha256, name, None)
        assert packages.check_import(form) == {packages.NAME: words}, name
        _refused_alike(packages.start_import, form, {packages.NAME: words})


def test_the_same_dataset_here_takes_the_runs_it_lacks(world, made, drive, b, manager,
                                                       monkeypatch):
    """C.2, C.4: a listed workspace with the same fingerprint takes the
    package (the first by name; the others are said); a run with the same
    checkpoint names and digests is here already; another run of a name here
    refuses the start; the fixture here is the package's by its digests."""
    from src.api.services import packages
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    root, _sources = b
    here = _same_dataset(world, root, "here")
    _same_dataset(world, root, "zz-also")
    base = run_dir(world, "base")
    shutil.copytree(base, here / RUNS_DIRNAME / LAYOUT / base.name)
    package = _on(drive, made["model"])

    preview = packages.preview_import(package.name)

    assert (preview.same_as, preview.into, preview.suggested) == (("here", "zz-also"), "here",
                                                                  None)
    assert preview.runs == ((LAYOUT, world.runs["base"], "already_here"),
                            (LAYOUT, world.runs["disease"], "new"))
    assert preview.fixture == "already_here"
    child = f"{RUNS_DIRNAME}/{LAYOUT}/{world.runs['disease']}/"
    from src.kg.package_format import read_manifest

    assert preview.need_bytes == sum(m.size for m in read_manifest(package).members
                                     if m.path.startswith(child))
    form = packages.ImportForm(package.name, preview.item.manifest_sha256, None, "here")
    assert packages.check_import(form, preview) == {}

    other = here / RUNS_DIRNAME / LAYOUT / world.runs["disease"] / "checkpoints"
    other.mkdir(parents=True)
    shutil.copyfile(base / "checkpoints" / "last.pt", other / "last.pt")
    preview = packages.preview_import(package.name)
    assert preview.runs[1] == (LAYOUT, world.runs["disease"], "conflict")
    problems = {packages.RUNS: f"Another run of this name is here: {world.runs['disease']}. "
                               "Nothing is replaced."}
    assert packages.check_import(form, preview) == problems
    calls = _recorded(manager, monkeypatch)
    _refused_alike(packages.start_import, form, problems)
    assert calls == []


def test_a_fixture_that_differs_here_refuses_the_runs_trained_on_it(world, made, drive, b,
                                                                    manager):
    """C.2, C.4: the same dataset here with a gene fixture that is not the
    package's: a gene run is refused by name (its fixture roles would not
    match), a base run is not; the fixture is never replaced."""
    from src.api.services import packages
    from src.kg.task_fixture import FIXTURE_DIR

    root, _sources = b
    here = _same_dataset(world, root, "here")
    samples = here / FIXTURE_DIR / "train_samples.json"
    samples.write_bytes(samples.read_bytes() + b"\n")
    package = _on(drive, made["gene"])

    preview = packages.preview_import(package.name)

    assert preview.fixture == "differs"
    assert preview.runs == ((LAYOUT, world.runs["base"], "new"),
                            (LAYOUT, world.runs["gene"], "fixture_differs"))
    form = packages.ImportForm(package.name, preview.item.manifest_sha256, None, "here")
    problems = {packages.FIXTURE: f"Its gene fixture differs from here's, so the run "
                                  f"{world.runs['gene']} cannot be added."}
    assert packages.check_import(form, preview) == problems
    _refused_alike(packages.start_import, form, problems)
    shutil.rmtree(here / FIXTURE_DIR)
    added = packages.preview_import(package.name)
    assert added.fixture == "added"
    assert added.runs[1] == (LAYOUT, world.runs["gene"], "new")
    # Review P4-R4 (a): the fixture added to the reused workspace is copied, so its bytes
    # count in the need beside the two new runs'.
    from src.kg.package_format import read_manifest
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    members = read_manifest(package).members
    fixture = sum(m.size for m in members
                  if m.path.startswith(f"workspace/{FIXTURE_DIR.parent.as_posix()}/"))
    runs = sum(m.size for m in members if m.path.startswith(f"{RUNS_DIRNAME}/"))
    assert fixture > 0 and added.need_bytes == fixture + runs


def test_each_source_is_to_add_already_kept_or_not_added_with_why(world, made, drive, b,
                                                                   tmp_path, monkeypatch,
                                                                   manager):
    """C.2: a source kept here is not copied again; one not kept is to add;
    with no usable source files folder each is not added, and the preview
    says why in the job's own words (the import still runs)."""
    from src.api.services import packages
    from src.evaluation.package_transfer import NO_SOURCES_FOLDER, SOURCES_FOLDER_UNUSABLE

    root, sources = b
    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    for role in ("mondo", "phenotype_hpoa", "genes_to_phenotype"):
        shutil.rmtree(sources / role)
    package = _on(drive, made["model"])

    preview = packages.preview_import(package.name)
    assert dict(preview.sources) == {"mondo": "to_add", "hpo": "already_kept",
                                     "phenotype_hpoa": "to_add",
                                     "genes_to_phenotype": "to_add"}
    assert preview.sources_cause is None
    _serve(monkeypatch, root=root, transfer=drive)
    unset = packages.preview_import(package.name)
    assert {state for _role, state in unset.sources} == {"not_added"}
    assert unset.sources_cause == NO_SOURCES_FOLDER
    _serve(monkeypatch, root=root, sources=tmp_path / "gone", transfer=drive)
    gone = packages.preview_import(package.name)
    assert {state for _role, state in gone.sources} == {"not_added"}
    assert gone.sources_cause == SOURCES_FOLDER_UNUSABLE
    form = packages.ImportForm(package.name, gone.item.manifest_sha256, WORKSPACE, None)
    assert packages.check_import(form, gone) == {}


def test_everything_here_already_is_said_and_refuses_the_start(world, made, drive, b,
                                                               manager, monkeypatch):
    """C.2's last relation, C.4: the same dataset, both runs here, the
    fixture here, every source kept: nothing to add, and the start refuses.
    The sources count (review P4-R1): with the runs and the fixture here and
    the source files folder empty, its four sources are to add ("Source to
    add"), so something is added and the import can start."""
    from src.api.services import packages
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    root, sources = b
    here = _same_dataset(world, root, "here")
    for task in ("base", "disease"):
        shutil.copytree(run_dir(world, task), here / RUNS_DIRNAME / LAYOUT / world.runs[task])
    package = _on(drive, made["model"])

    adds = packages.preview_import(package.name)
    assert {state for _layout, _run, state in adds.runs} == {"already_here"}
    assert adds.fixture == "already_here" and adds.need_bytes == 0
    assert {state for _role, state in adds.sources} == {"to_add"} and len(adds.sources) == 4
    assert adds.nothing_to_add is False
    reuse = packages.ImportForm(package.name, adds.item.manifest_sha256, None, "here")
    assert packages.check_import(reuse, adds) == {}

    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    preview = packages.preview_import(package.name)

    assert preview.nothing_to_add is True and preview.need_bytes == 0
    form = packages.ImportForm(package.name, preview.item.manifest_sha256, None, "here")
    problems = {packages.HERE: packages.EVERYTHING_HERE}
    assert packages.check_import(form, preview) == problems
    calls = _recorded(manager, monkeypatch)
    _refused_alike(packages.start_import, form, problems)
    assert calls == []


def test_check_import_says_each_problem_in_the_words_the_start_refuses_with(
        world, made, drive, b, manager, monkeypatch, tmp_path):
    """C.3 step 2 (A14): a package not listed, one not complete, a record or
    a mode other than the ones previewed, too little room, no transfer folder:
    each field's words, and the start's refusal is the same."""
    from src.api.services import packages
    from src.config import server_settings
    from src.kg.package_format import read_manifest
    from src.kg.workspace_build import MIN_FREE_BYTES
    from src.utils.file_modes import size_words

    root, sources = b
    package = _on(drive, made["model"])
    sha256 = packages.preview_import(package.name).item.manifest_sha256
    short = Path(shutil.copytree(made["model"], drive / "short"))
    (short / "workspace" / "kg.json").unlink()
    files = len(read_manifest(short).members)

    cases = [
        (packages.ImportForm("nope", sha256, WORKSPACE, None),
         {packages.PACKAGE: "'nope' is not a package the server lists in the transfer folder."}),
        (packages.ImportForm("short", sha256, WORKSPACE, None),
         {packages.PACKAGE: f"The package is incomplete: 1 of its {files} files is missing or "
                            "shorter than listed."}),
        (packages.ImportForm(package.name, "0" * 64, WORKSPACE, None),
         {packages.PACKAGE: packages.CHANGED}),
        (packages.ImportForm(package.name, sha256, None, "fixture"),
         {packages.PACKAGE: packages.CHANGED}),
    ]
    for form, problems in cases:
        assert packages.check_import(form) == problems, form
        _refused_alike(packages.start_import, form, problems)

    form = packages.ImportForm(package.name, sha256, WORKSPACE, None)
    need = packages.preview_import(package.name).need_bytes
    real = shutil.disk_usage
    monkeypatch.setattr(packages.shutil, "disk_usage",
                        lambda path: real(path)._replace(free=need + MIN_FREE_BYTES - 1))
    problems = {packages.SPACE: f"Needs {size_words(need + MIN_FREE_BYTES)} free here, "
                                f"{size_words(need + MIN_FREE_BYTES - 1)} is free."}
    assert packages.check_import(form) == problems
    _refused_alike(packages.start_import, form, problems)
    monkeypatch.setattr(packages.shutil, "disk_usage", real)

    _serve(monkeypatch, root=root, sources=sources)
    problems = {packages.TRANSFER: server_settings.TRANSFER_DIR_NOT_SET}
    assert packages.check_import(form) == problems
    _refused_alike(packages.start_import, form, problems)
    # Its drive unplugged: the setting's own neutral sentence, the one source of the words
    # (review P2R-1; NF-2, 2026-12-02).
    _serve(monkeypatch, root=root, sources=sources, transfer=tmp_path / "unplugged")
    problems = {packages.TRANSFER: server_settings.TRANSFER_DIR_NOT_THERE}
    assert packages.check_import(form) == problems
    _refused_alike(packages.start_import, form, problems)
    _serve(monkeypatch, sources=sources, transfer=drive)
    problems = {packages.WORKSPACES_ROOT: server_settings.workspaces_root().problem}
    assert packages.check_import(form) == problems
    _refused_alike(packages.start_import, form, problems)

    # Review P4-R4 (b): a form for the workspace that holds the dataset names no new one; the
    # same form with a new name too is not the one previewed.
    _serve(monkeypatch, root=root, sources=sources, transfer=drive)
    _same_dataset(world, root, "here")
    assert packages.check_import(packages.ImportForm(package.name, sha256, None, "here")) == {}
    form = packages.ImportForm(package.name, sha256, "other", "here")
    problems = {packages.PACKAGE: packages.CHANGED}
    assert packages.check_import(form) == problems
    _refused_alike(packages.start_import, form, problems)


def test_an_import_starts_with_plain_inputs_and_owns_only_its_staging(world, made, drive, b,
                                                                      manager, monkeypatch):
    """C.3: the child's command line names the package, the record's digest,
    the drive's device and the folders; the record keeps the form as plain
    data, which Import again refills the form from; the owned paths are a new
    workspace's ``.build-<job_id>`` and the acquisition's staging, or a reused
    workspace's ``.incoming/<job_id>``, each passing the runner's rule."""
    from src.api.services import packages
    from src.api.services.training_manager import INPUTS_WORKSPACES_ROOT, _owned_path_problem

    root, sources = b
    package = _on(drive, made["model"])
    calls = _recorded(manager, monkeypatch)
    sha256 = packages.preview_import(package.name).item.manifest_sha256
    form = packages.ImportForm(package.name, sha256, WORKSPACE, None)

    assert packages.start_import(form)["success"]

    ((kind, call),) = calls
    job_id, args, inputs = call["job_id"], call["args"], call["inputs"]
    assert kind == packages.IMPORT_KIND
    assert args == ["--package-dir", str(drive.resolve() / package.name),
                    "--manifest-sha256", sha256, "--workspaces-root", str(root.resolve()),
                    "--device", str(os.stat(drive).st_dev), "--name", WORKSPACE,
                    "--sources-dir", str(sources.resolve())]
    assert set(inputs) == {"package", "manifest_sha256", INPUTS_WORKSPACES_ROOT, "sources_dir",
                           "workspace", "runs", "sources"}
    assert inputs["workspace"] == {"action": "new", "name": WORKSPACE}
    assert json.loads(json.dumps(inputs, allow_nan=False)) == inputs
    assert packages.ImportForm.from_inputs(inputs) == form
    assert call["owned_paths"] == [root.resolve() / f".build-{job_id}",
                                   sources.resolve() / ".incoming" / job_id]
    for path in call["owned_paths"]:
        assert _owned_path_problem(path, job_id, inputs) is None

    _same_dataset(world, root, "here")
    reuse = packages.ImportForm(package.name, sha256, None, "here")
    assert packages.start_import(reuse)["success"]
    job_id, args, inputs = calls[-1][1]["job_id"], calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert args[args.index("--into") + 1] == "here" and "--name" not in args
    assert inputs["workspace"] == {"action": "reuse", "name": "here"}
    assert packages.ImportForm.from_inputs(inputs) == reuse
    owned = calls[-1][1]["owned_paths"]
    assert owned[0] == root.resolve() / "here" / ".incoming" / job_id
    for path in owned:
        assert _owned_path_problem(path, job_id, inputs) is None
