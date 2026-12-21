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
    export_request,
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


def _as_recorded(form, inputs):
    """`form` as Export again refills it from the job's `inputs`: its model with the
    fingerprint its export recorded (`ModelChoice.sha256`, KI-EXPORT-RETRY-IDENTITY)."""
    from dataclasses import replace

    return replace(form, model=replace(form.model, sha256=inputs["model"]["sha256"]))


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
         {packages.MODEL: "The model to export is not listed in this workspace now."}),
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


#: N3 fix round 3 (BACKLOG 122): the stages of one kept source file's read the system may
#: refuse (the receipt's read, the digest folder's listing, the file's check, the digest
#: folder's check), by its verb, and the errnos each is refused with.
N3_STAGES = {"receipt": "read", "listing": "list", "check": "check", "digest_check": "check"}
N3_ERRNOS = ("EMFILE", "ENFILE", "EIO", "EACCES", "EPERM")


def _n3_refused_hpo(monkeypatch, sources, sha256, stage, errno_name, marker):
    """The kept HPO file `sha256` in the store `sources`, `stage`'s call on it refused with
    ``OSError(errno, marker, path)`` while ``armed["on"]``; and the store's words for it
    (`source_store`: the stage, the class and the administrator's step)."""
    import errno

    from src.config import system_refusals
    from tests.fixtures.refused_reads import CLASSES

    directory = sources / "hpo" / sha256
    [receipt] = directory.glob("receipt-*.json")
    [kept] = [p for p in directory.iterdir() if not p.name.startswith("receipt-")]
    code = getattr(errno, errno_name)
    armed = {"on": True}
    real_open, real_iterdir, real_lstat, real_stat = Path.open, Path.iterdir, Path.lstat, Path.stat

    def refused(path):
        raise OSError(code, marker, str(path))

    def opened(path, *args, **kwargs):
        if armed["on"] and stage == "receipt" and path == receipt:
            refused(path)
        return real_open(path, *args, **kwargs)

    def listed(path):
        if armed["on"] and stage == "listing" and path == directory:
            refused(path)
        return real_iterdir(path)

    def checked(path):
        if armed["on"] and stage == "check" and path == kept:
            refused(path)
        return real_lstat(path)

    def stated(path, *args, **kwargs):
        if armed["on"] and stage == "digest_check" and path == directory:
            refused(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(Path, "stat", stated)
    words = system_refusals.words(CLASSES[errno_name], N3_STAGES[stage])
    step = system_refusals.next_step(CLASSES[errno_name])
    # K01 part 2, fix round 5 (the fifth probe's F4, 2026-12-21): the digest folder is named by
    # the file it holds, never by its server path.
    folder = f"the directory for the hpo file {sha256[:12]}"
    said = {"receipt": f"the receipt {receipt.name} cannot be read ({words}); {step}",
            "listing": f"{folder} cannot be listed ({words}); {step}",
            "check": f"{kept.name} cannot be checked ({words}); {step}",
            "digest_check": f"{folder} cannot be checked ({words}); {step}"}[stage]
    return armed, said


@pytest.mark.parametrize("stage", sorted(N3_STAGES))
@pytest.mark.parametrize("errno_name", N3_ERRNOS)
def test_a_kept_source_whose_read_the_system_refuses_is_said_so_never_not_kept(
        at_a, drive, manager, monkeypatch, caplog, stage, errno_name):
    """**N3 fix round 3, P3-1 and P3-3** (BACKLOG 122; the probe of wt/n3's head a648cd25,
    2026-12-20): an export's plan (`_sources_part`) counted every refusal of the store's
    `resolve_entry` as a file not kept, so a kept HPO file whose receipt's read, digest
    folder's listing or file's check the system refused was "Not all 4 are kept here: HPO."
    in Export…'s source files box, `check_export` and `start_export`, which sends the
    operator to a Get the store refuses too; and a refused check of its digest folder raised
    the system's error out of `plan_export`, so Export… could not be drawn for the workspace
    even with the source files not chosen. Now the plan says that role in the store's words
    (its stage, the class, the administrator's step), names it as not read
    (`ExportPlan.sources_unread`), a form without the source files has no problem, one with
    them is refused in the same words at its start, nothing of it shows the system's text,
    the store's log has the read once a plan, and the next plan, the cause gone, sends them."""
    import logging

    from src.api.services import packages

    world = at_a
    marker = f"N3_FIX3_EXPORT_{stage}_{errno_name}"
    armed, said = _n3_refused_hpo(monkeypatch, world.sources, world.digests["hpo"], stage,
                                  errno_name, marker)
    cause = f"{packages.ROLE_NAMES['hpo']}: {said}"
    form, unticked = _form(world, name="ok"), _form(world, name="ok", sources=False)
    with caplog.at_level(logging.WARNING):
        plan = packages.plan_export(unticked)
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert plan.sources_cause == cause and plan.sources_bytes is None
    assert plan.sources_unread == ("hpo",)
    assert len(logged) == 1, "the store logs the read once, where it is caught"
    assert packages.check_export(unticked, plan) == {}
    problems = {packages.SOURCES: cause}
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)
    assert [text for text in (marker, "Errno", "OSError", "Not all") if text in cause] == []

    armed["on"] = False
    plan = packages.plan_export(form)
    assert (plan.sources_cause, plan.sources_unread) == (None, ())
    assert packages.check_export(form, plan) == {}


@pytest.mark.parametrize("read", ["record", "manifest"])
@pytest.mark.parametrize("errno_name", N3_ERRNOS)
def test_a_dataset_record_whose_read_the_system_refuses_never_names_no_source_files(
        at_a, drive, manager, monkeypatch, caplog, read, errno_name):
    """**N3 fix round 4, P4-1** (BACKLOG 122; the probe of wt/n3's head 893de11f,
    2026-12-20): the plan read the source files the workspace's dataset record names
    (`_named_sources`) and took any refused read for a record that names none, so a record
    (R2) or a manifest whose read the system refused was "It names no source files." in
    Export…'s source files box, `check_export` and `start_export`, while the same answer's
    workspace line said R2's words. Now the plan says that read in its words (R2's for the
    record; for the manifest, the file, the class and the administrator's step), marks it a
    refusal (`ExportPlan.sources_refused`), a form without the source files has no sources
    problem, one with them is refused in the same words at its start, nothing of it shows the
    system's text, each refused read is logged once, and the next plan, the cause gone, sends
    the 4 files."""
    import errno
    import logging

    from src.api.services import packages
    from src.config import system_refusals
    from src.kg.provenance import PROVENANCE_FILENAME
    from tests.fixtures.refused_reads import CLASSES

    world = at_a
    ws = (world.root / WORKSPACE).resolve()
    record, manifest = ws / PROVENANCE_FILENAME, ws / "split_manifest.json"
    target = record if read == "record" else manifest
    marker = f"N3_FIX4_EXPORT_{read}_{errno_name}"
    code = getattr(errno, errno_name)
    armed, refused = {"on": True}, []
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if armed["on"] and os.path.realpath(path) == str(target):
            refused.append(path)
            raise OSError(code, marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    words = system_refusals.words(CLASSES[errno_name], system_refusals.READ)
    step = system_refusals.next_step(CLASSES[errno_name])
    cause = (f"{record} could not be read ({words}), so whether it is the record {manifest} "
             f"binds cannot be established (unverifiable). {step}" if read == "record"
             else f"{manifest} could not be read ({words}). {step}")
    form, unticked = _form(world, name="ok"), _form(world, name="ok", sources=False)
    with caplog.at_level(logging.WARNING):
        plan = packages.plan_export(unticked)
    assert plan.sources_cause == cause, plan.sources_cause
    assert plan.sources_refused and plan.sources_bytes is None
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    if read == "record":
        # Each read of the record logged once, where R2's reader catches it (the workspace
        # list's and the plan's).
        assert refused and len(logged) == len(refused), "each refused read is logged once"
    else:
        # The reads that say it logged once each: the workspace list's (since fix round 5,
        # probe 4's O1) and the plan's; the checkpoints list's read of the fingerprint says
        # nothing (the fingerprint is left unknown), so it logs nothing.
        assert len(logged) == 2 and all(str(manifest) in rec.getMessage() for rec in logged)
    assert packages.SOURCES not in packages.check_export(unticked, plan)
    assert packages.check_export(form)[packages.SOURCES] == cause
    started = packages.start_export(form)
    assert started["success"] is False and started["job_id"] is None
    assert started["problems"][packages.SOURCES] == cause
    assert [text for text in (marker, "Errno", "OSError", "names no source") if text in cause] == []

    armed["on"] = False
    plan = packages.plan_export(form)
    assert (plan.sources_cause, plan.sources_refused, len(plan.sources)) == (None, False, 4)
    assert packages.check_export(form, plan) == {}


def test_two_roles_refused_by_different_classes_say_each_step_once_as_its_own_sentence(
        at_a, drive, manager, monkeypatch):
    """**N3 fix round 5, P4-2** (BACKLOG 122; the probe of wt/n3's head 893de11f): the
    export plan says the roles whose kept file's read the system refused together
    (`system_refusals.said_together`), each class's next step once after them all; it joined
    those steps, each ending with its full stop, by "; ", so the service's reply, refusal and
    log read "…then try again.; Ask the administrator …". Now the steps follow the roles'
    words after one "; ", each its own sentence; the plan, `check_export` and `start_export`
    say the same words."""
    import errno

    from src.api.services import packages
    from src.config import system_refusals
    from src.config.kg_sources import SOURCE_ROLES

    world = at_a
    classes = {"hpo": (errno.EIO, system_refusals.OTHER_CAUSE),
               "mondo": (errno.EACCES, system_refusals.PERMISSION)}
    receipts = {}
    for role in classes:
        [receipt] = (world.sources / role / world.digests[role]).glob("receipt-*.json")
        receipts[receipt] = role
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if path in receipts:
            raise OSError(classes[receipts[path]][0], "N3R5_TOGETHER", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    order = [role for role in SOURCE_ROLES if role in classes]
    named = {role: next(name for name, of in receipts.items() if of == role).name
             for role in order}
    cause = "; ".join(
        f"{packages.ROLE_NAMES[role]}: the receipt {named[role]} cannot be read "
        f"({system_refusals.words(classes[role][1], 'read')})" for role in order) + "; " + \
        " ".join(system_refusals.next_step(classes[role][1]) for role in order)
    form = _form(world, name="ok")
    plan = packages.plan_export(form)
    assert plan.sources_cause == cause, plan.sources_cause
    assert ".;" not in cause and "N3R5_TOGETHER" not in cause
    problems = {packages.SOURCES: cause}
    assert packages.check_export(form) == problems
    _refused_alike(packages.start_export, form, problems)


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
                           "include_sources", "sources", "include_ancestors",
                           "include_results", "registry", "transfer_dir", "device"}
    assert (inputs["include_ancestors"], inputs["include_results"], inputs["registry"]) == (
        True, False, None)
    assert json.loads(json.dumps(inputs, allow_nan=False)) == inputs
    assert packages.ExportForm.from_inputs(inputs) == _as_recorded(form, inputs)
    assert call["owned_paths"] == [drive.resolve() / ".incoming" / job_id]
    for path in call["owned_paths"]:
        assert _owned_path_problem(path, job_id, inputs) is None
    whole = _form(task=None, sources=False, name="whole")
    assert packages.start_export(whole)["success"]
    assert packages.ExportForm.from_inputs(calls[-1][1]["inputs"]) == whole
    assert "--run" not in calls[-1][1]["args"] and "--model" not in calls[-1][1]["args"]


def _moved(path):
    """`path`'s checkpoint saved again with one weight moved: the same file, another model."""
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)

    def move(value):
        for item in value.values():
            if isinstance(item, torch.Tensor) and item.is_floating_point() and item.numel():
                item.reshape(-1)[0] += 0.125
                return True
            if isinstance(item, dict) and move(item):
                return True
        return False

    assert move(data)
    torch.save(data, path)


def test_export_again_retries_the_model_its_export_recorded_and_no_other(world, tmp_path,
                                                                         monkeypatch, manager):
    """**The regression** (KI-EXPORT-RETRY-IDENTITY, Codex's review of 4f634d2, its probe
    ``probe_retry_identity.py`` turned round): at 4f634d2 Export again refilled its model from
    the record's workspace and key alone (`job_model`, `form_of`, `ModelChoice`), so a file
    replaced at that key was planned, recorded and exported as the retry under a form naming
    the original fingerprint. Export again keeps the fingerprint its export recorded, through
    the record restored, the form, the plan and the worker's argument: the unchanged model
    retries; a replaced one is refused before it starts, in words to choose it again, and one
    replaced after planning by the worker's own check; a record naming no fingerprint is
    refused; a new export of the file, chosen again, exports what it holds now."""
    from src.api.services import packages
    from src.evaluation.package_transfer import TransferRefused, export_package
    from src.webui.components import model_export as me

    mine = copy_world(world, tmp_path / "a")
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    calls = _recorded(manager, monkeypatch)
    last = run_dir(mine, "disease") / "checkpoints" / "last.pt"
    original = sha(last)
    assert packages.start_export(_form(mine))["success"]
    inputs = calls[-1][1]["inputs"]
    assert inputs["model"]["sha256"] == original
    # The failed job as a restart reads its record back.
    job = {"job_id": calls[-1][1]["job_id"], "status": "failed",
           "inputs": json.loads(json.dumps(inputs)), "error": "The drive was removed."}
    model, values = me.job_model(job), me.recorded_values(job)

    # The model unchanged: Export again retries it, the worker given its recorded fingerprint.
    assert packages.start_export(me.form_of(model, values))["success"]
    args = calls[-1][1]["args"]
    assert args[args.index("--model") + 1] == f"{_key(mine, 'disease')}={original}"
    assert calls[-1][1]["inputs"]["model"]["sha256"] == original

    _moved(last)
    changed = sha(last)
    assert changed != original
    # Replaced after that plan: the worker's own check refuses the fingerprint it was given.
    with pytest.raises(TransferRefused, match="changed since it was chosen"):
        export_package(export_request(mine, drive, name="retry", sources=False,
                                      model=(LAYOUT, mine.runs["disease"], "last.pt", original)),
                       progress=None)
    # Replaced before: the form still names the export's model and refuses it, in words to
    # choose the model again; the start refuses with the same words and starts nothing.
    cache, plan, why = me.plan_for(model, values, None)
    parts = me.form_parts(model, plan, why, values, allowed=True, slot=None, touched=False,
                          said=None, again=job)
    assert original[:12] in parts["goes"] and changed[:12] not in parts["goes"]
    assert parts["go"]["interactive"] is False
    assert "start a new export" in parts["line"]
    started = len(calls)
    _refused_alike(packages.start_export, me.form_of(model, values),
                   {packages.MODEL: packages.RETRY_CHANGED})
    _refused_alike(packages.start_export, packages.ExportForm.from_inputs(job["inputs"]),
                   {packages.MODEL: packages.RETRY_CHANGED})
    # A record naming no fingerprint (none, empty, not one) is not retried by guesswork.
    for digest in (None, "", "abc", original.upper()):
        named = {k: v for k, v in inputs["model"].items() if k != "sha256"}
        old = {**inputs, "model": named if digest is None else {**named, "sha256": digest}}
        _refused_alike(packages.start_export, packages.ExportForm.from_inputs(old),
                       {packages.MODEL: packages.RETRY_UNRECORDED})
        again = {**job, "inputs": old}
        _refused_alike(packages.start_export,
                       me.form_of(me.job_model(again), me.recorded_values(again)),
                       {packages.MODEL: packages.RETRY_UNRECORDED})
    assert len(calls) == started

    # The model chosen again, a new export: the retry's plan is not reused for it, and it
    # exports what the file holds now.
    chosen = {"workspace": WORKSPACE, "key": _key(mine, "disease")}
    _cache, fresh, why = me.plan_for(chosen, values, cache)
    assert why is None and fresh is not plan and fresh.record_cause is None
    assert packages.start_export(me.form_of(chosen, values))["success"]
    args = calls[-1][1]["args"]
    assert args[args.index("--model") + 1] == f"{_key(mine, 'disease')}={changed}"
    assert calls[-1][1]["inputs"]["model"]["sha256"] == changed
    # A dataset package names no model, recorded or chosen.
    assert packages.ExportForm.from_inputs({**inputs, "contents": "workspace",
                                            "model": None}).model is None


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
    # The integration's F5 (2026-12-02): the sources' bytes, which go to the source files
    # folder, are counted apart (the preview said none, so To copy read as the whole cost).
    assert preview.sources_bytes == sum(m.size for m in manifest.members
                                        if m.path.startswith("sources/")) > 0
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
    from src.kg.package_format import read_manifest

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
    # F5: the bytes of the three to add, never the kept one's.
    carried = {source.role: source.filename for source in read_manifest(package).sources}
    sizes = {m.path: m.size for m in read_manifest(package).members}
    assert preview.sources_bytes == sum(sizes[f"sources/{carried[role]}"] for role in
                                        ("mondo", "phenotype_hpoa", "genes_to_phenotype"))
    _serve(monkeypatch, root=root, transfer=drive)
    unset = packages.preview_import(package.name)
    assert {state for _role, state in unset.sources} == {"not_added"}
    assert unset.sources_cause == NO_SOURCES_FOLDER and unset.sources_bytes == 0
    _serve(monkeypatch, root=root, sources=tmp_path / "gone", transfer=drive)
    gone = packages.preview_import(package.name)
    assert {state for _role, state in gone.sources} == {"not_added"}
    assert gone.sources_cause == SOURCES_FOLDER_UNUSABLE
    form = packages.ImportForm(package.name, gone.item.manifest_sha256, WORKSPACE, None)
    assert packages.check_import(form, gone) == {}


@pytest.mark.parametrize("stage", sorted(N3_STAGES))
@pytest.mark.parametrize("errno_name", N3_ERRNOS)
def test_a_source_kept_here_whose_read_the_system_refuses_is_never_to_add(
        world, made, drive, b, manager, monkeypatch, stage, errno_name):
    """**N3 fix round 3** (BACKLOG 122; the probe of wt/n3's head a648cd25): the import's
    preview took a source this store keeps, whose read the system refused (the store's
    `resolve` refusal, by its class: `SourceRefused.cause`), for one not kept: "to add", its
    bytes counted, though the import's acquisition is refused beside that kept copy (N3 fix
    round 1, F1), so it adds nothing. It is "not_added" now, with the store's words for it
    (`ImportPreview.sources_causes`, as `results_causes` says a result not added), not
    counted to add, never the system's text; the other sources keep their states; the next
    preview, the cause gone, reads it as already kept here."""
    from src.api.services import packages

    root, sources = b
    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    package = _on(drive, made["model"])
    marker = f"N3_FIX3_IMPORT_{stage}_{errno_name}"
    armed, said = _n3_refused_hpo(monkeypatch, sources, world.digests["hpo"], stage,
                                  errno_name, marker)

    preview = packages.preview_import(package.name)
    assert dict(preview.sources)["hpo"] == "not_added"
    assert dict(preview.sources) == {"mondo": "already_kept", "hpo": "not_added",
                                     "phenotype_hpoa": "already_kept",
                                     "genes_to_phenotype": "already_kept"}
    assert (preview.sources_cause, dict(preview.sources_causes), preview.sources_bytes) == (
        None, {"hpo": said}, 0)
    assert [text for text in (marker, "Errno", "OSError") if text in said] == []
    armed["on"] = False
    again = packages.preview_import(package.name)
    assert {state for _role, state in again.sources} == {"already_kept"}
    assert dict(again.sources_causes) == {}


def _two_receipts_refused(monkeypatch, sources, digests, faults, marker):
    """Each role's kept file in `faults` with a second receipt beside its first (a copy, named
    after it), and both receipts' reads refused by the system, each with its errno's name in
    `faults[role]` (a role with one name: its one receipt): the refused receipts by role, in
    the order the store reads them, and their classes."""
    import errno

    from tests.fixtures.refused_reads import CLASSES

    refused, by_path = {}, {}
    for role, names in faults.items():
        directory = sources / role / digests[role]
        [first] = directory.glob("receipt-*.json")
        receipts = [first]
        if len(names) == 2:
            second = first.with_name(first.name.replace("receipt-2", "receipt-3", 1))
            assert second != first
            shutil.copyfile(first, second)
            receipts.append(second)
        refused[role] = [(receipt, CLASSES[name])
                       for receipt, name in zip(receipts, names, strict=True)]
        by_path.update((receipt, getattr(errno, name))
                       for receipt, name in zip(receipts, names, strict=True))
    armed = {"on": True}
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if armed["on"] and path in by_path:
            raise OSError(by_path[path], marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    return armed, refused


def _store_words(refused):
    """The store's words for one kept file's refused receipts: the facts, then each distinct
    step once, its own sentence (N3 fix round 7)."""
    from src.config import system_refusals

    facts = "; ".join(f"the receipt {receipt.name} cannot be read "
                      f"({system_refusals.words(cls, 'read')})" for receipt, cls in refused)
    steps = dict.fromkeys(system_refusals.next_step(cls) for _receipt, cls in refused)
    return facts, tuple(steps)


@pytest.mark.parametrize("pair", [("EIO", "EACCES"), ("EMFILE", "EACCES"), ("EIO", "EIO")],
                         ids="+".join)
def test_a_kept_source_with_two_receipts_refused_by_two_classes_is_previewed_each_step_once(
        world, made, drive, b, manager, monkeypatch, pair):
    """**N3 fix round 7, P7-1** (BACKLOG 122; probe 7 of wt/n3's head 89c0f6fe, 2026-12-21):
    the import's preview says a source kept here whose read the system refused in the store's
    words (`ImportPreview.sources_causes`), which joined two receipts' refusals by two classes
    and their steps with "; ": "…then try again.; Ask the administrator …", in the service's
    reply and the form's Source files line. Now the facts, then each distinct step once, its
    own sentence; the form's line says each step once; never the system's text; the next
    preview, the fault gone, reads it as already kept here."""
    import re
    from html import unescape

    from src.api.services import packages
    from src.webui.components import datasets_packages as dp

    root, sources = b
    shutil.rmtree(sources)
    shutil.copytree(world.sources, sources)
    package = _on(drive, made["model"])
    marker = "N3_FIX7_PREVIEW_" + "_".join(pair)
    armed, refused = _two_receipts_refused(monkeypatch, sources, world.digests, {"hpo": pair},
                                           marker)
    facts, steps = _store_words(refused["hpo"])
    preview = packages.preview_import(package.name)
    assert dict(preview.sources)["hpo"] == "not_added"
    assert dict(preview.sources_causes) == {"hpo": f"{facts}; {' '.join(steps)}"}, \
        preview.sources_causes
    line = " ".join(re.sub(r"<[^>]+>", " ", unescape(dp.sources_words(preview))).split())
    shown = json.dumps(dict(preview.sources_causes)) + line
    assert ".;" not in shown and "again.." not in shown, shown
    assert [line.count(step) for step in steps] == [1] * len(steps), line
    assert [text for text in (marker, "Errno", "OSError") if text in shown] == []
    armed["on"] = False
    assert {state for _role, state in packages.preview_import(package.name).sources} == \
        {"already_kept"}


def test_an_export_plan_says_two_roles_one_with_two_refused_receipts_each_step_once(
        at_a, drive, manager, monkeypatch, tmp_path):
    """**N3 fix round 7, the sweep: the export plan's box** (`packages._sources_part`, P4-2's
    reader): the HPO file's two receipts refused by two classes (EIO, EACCES) and the MONDO
    file's one receipt by the first (EIO). The box said the roles together by splitting each
    store's words at "; "; the store's words now say their steps after the facts as
    sentences, so the box takes each role's facts and steps from the refusal's fields
    (`SourceRefused.steps`): the roles' facts, then each distinct step once."""
    from src.api.services import packages

    world = at_a
    sources = tmp_path / "sources"
    shutil.copytree(world.sources, sources)
    _serve(monkeypatch, root=world.root, sources=sources, transfer=drive)
    marker = "N3_FIX7_PLAN"
    _armed, refused = _two_receipts_refused(
        monkeypatch, sources, world.digests, {"mondo": ("EIO",), "hpo": ("EIO", "EACCES")},
        marker)
    said = {role: _store_words(refused[role]) for role in refused}
    steps = dict.fromkeys(step for _facts, role_steps in said.values() for step in role_steps)
    cause = (f"MONDO: {said['mondo'][0]}; HPO: {said['hpo'][0]}; " + " ".join(steps))
    form = _form(world, name="ok")
    plan = packages.plan_export(form)
    assert plan.sources_cause == cause, plan.sources_cause
    assert len(steps) == 2 and [cause.count(step) for step in steps] == [1, 1]
    assert ".;" not in cause and marker not in cause
    assert packages.check_export(form) == {packages.SOURCES: cause}


def _refusing(monkeypatch, read, root, here, code, marker):
    """The read of a dataset here that tells whether it is the package's, refused by the
    system with ``OSError(code, marker)`` while `armed`: the workspaces root's listing
    (``root``, R1), the split manifest's read (``manifest``) or the entry's resolve
    (``resolve``, K00 §7 item 8 point 2) of the workspace `here`."""
    armed = {"on": True}
    if read == "root":
        real_list = Path.iterdir

        def lister(self):
            if armed["on"] and Path(self) == Path(root):
                raise OSError(code, marker, str(self))
            return real_list(self)
        monkeypatch.setattr(Path, "iterdir", lister)
    elif read == "manifest":
        target = (here / "split_manifest.json").resolve()
        real_open = Path.open

        def opener(self, *args, **kwargs):
            if armed["on"] and Path(self).resolve() == target:
                raise OSError(code, marker, str(self))
            return real_open(self, *args, **kwargs)
        monkeypatch.setattr(Path, "open", opener)
    else:
        real_resolve = Path.resolve

        def resolve(self, strict=False):
            if armed["on"] and self.name == here.name and \
                    real_resolve(self.parent) == real_resolve(Path(root)):
                raise OSError(code, marker, str(self))
            return real_resolve(self, strict=strict)
        monkeypatch.setattr(Path, "resolve", resolve)
    return armed


@pytest.mark.parametrize("read", ["manifest", "resolve", "root"])
@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_a_dataset_here_whose_read_the_system_refuses_is_never_taken_for_absent(
        world, made, drive, b, manager, monkeypatch, caplog, read, errno_name):
    """**N3 fix round 6, P6-2** (BACKLOG 122; the probe of wt/n3's head 5a6614b3,
    2026-12-20): the import preview finds the workspace holding the package's dataset by the
    listed workspaces' fingerprints (`same_as`). It dropped the workspaces root's listing
    refused (R1, `Listing.problem`) and took a workspace whose split manifest's read, or
    whose entry's resolve, the system refused (its fingerprint unknown) for another dataset,
    so it offered the package as a new dataset: "A workspace named fixture holds another
    dataset here. Choose a new name." (or "Something named fixture is in the workspaces
    folder already"), every run new, the refused read said nowhere; an import under a new
    name then made a second workspace of the same dataset. Now the preview refuses: whether
    the dataset is here cannot be known, in the read's words by its class with its step;
    `check_import` and `start_import` refuse in the same words, as new or into it, so no
    second copy is started; the form's read says it, with no preview; each refused read is
    logged once; with the fault gone the preview goes into the workspace here."""
    import errno
    import logging

    from src.api.services import packages
    from src.api.services.server_lists import ServerListRefused
    from src.config import system_refusals
    from src.webui.components import datasets_packages as dp
    from tests.fixtures.refused_reads import CLASSES

    root, _sources = b
    here = _same_dataset(world, root, WORKSPACE)
    package = _on(drive, made["model"])
    sha256 = packages.preview_import(package.name).item.manifest_sha256
    marker, refused = f"N3R6_PREVIEW_{read}_{errno_name}", CLASSES[errno_name]
    step = system_refusals.next_step(refused)
    said = {"root": f"cannot be listed ({system_refusals.words(refused, 'list')}). {step}",
            "manifest": f"{(here / 'split_manifest.json').resolve()} could not be read "
                        f"({system_refusals.words(refused, 'read')}). {step}",
            "resolve": f"{WORKSPACE} cannot be resolved "
                       f"({system_refusals.words(refused, 'resolve')}). {step}"}[read]
    armed = _refusing(monkeypatch, read, root, here, getattr(errno, errno_name), marker)
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(ServerListRefused) as caught:
        packages.preview_import(package.name)
    words = str(caught.value)
    assert words.startswith("Whether this package's dataset is here already cannot be known: ")
    assert words.endswith(said), words
    assert [text for text in (marker, "Errno", "OSError", "another dataset", "Something named")
            if text in words] == [], words
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
    for name, into in ((f"{WORKSPACE}2", None), (WORKSPACE, None), (None, WORKSPACE)):
        form = packages.ImportForm(package.name, sha256, name, into)
        assert packages.check_import(form) == {packages.PACKAGE: words}, (name, into)
    _refused_alike(packages.start_import,
                   packages.ImportForm(package.name, sha256, f"{WORKSPACE}2", None),
                   {packages.PACKAGE: words})
    drawn = dp.read_import(package.name)
    assert drawn["preview"] is None and "cannot be known" in drawn["problem"], drawn["problem"]
    assert marker not in drawn["problem"]
    assert sorted(os.listdir(root)) == [WORKSPACE]

    armed["on"] = False
    again = packages.preview_import(package.name)
    assert (again.same_as, again.into, again.suggested) == ((WORKSPACE,), WORKSPACE, None)
    assert packages.check_import(packages.ImportForm(package.name, sha256, None, WORKSPACE),
                                 again) == {}


@pytest.mark.parametrize("read", ["manifest", "root"])
def test_check_import_says_no_false_name_while_a_workspace_read_is_refused(
        world, made, drive, b, manager, monkeypatch, read):
    """**N3 fix round 6, P6-2 at the form's check** (BACKLOG 122): `check_import` reads the
    workspaces again for a new workspace's name, and dropped the same two refusals: the root's
    listing refused (R1) said nothing (a name looked free), and a listed workspace whose split
    manifest's read was refused was "A workspace named fixture holds another dataset here".
    Now R1's words for the workspaces root, and, for a workspace whose dataset is unknown, the
    fact that its name is taken, never another dataset."""
    import errno
    from dataclasses import replace

    from src.api.services import packages
    from src.config import system_refusals

    root, _sources = b
    package = _on(drive, made["model"])
    if read == "root":
        preview = packages.preview_import(package.name)
        assert preview.into is None
        here = root / WORKSPACE
    else:
        here = _same_dataset(world, root, WORKSPACE)
        # A preview made before the dataset came here: the form offers a new workspace.
        preview = replace(packages.preview_import(package.name), same_as=(), into=None,
                          suggested=WORKSPACE, suggested_taken=False)
    form = packages.ImportForm(package.name, preview.item.manifest_sha256, WORKSPACE, None)
    armed = _refusing(monkeypatch, read, root, here, errno.EIO, "N3R6_CHECK_NAME")
    problems = packages.check_import(form, preview)
    step = system_refusals.next_step(system_refusals.OTHER_CAUSE)
    if read == "root":
        assert list(problems) == [packages.WORKSPACES_ROOT], problems
        assert problems[packages.WORKSPACES_ROOT].startswith("The workspaces root ")
        assert problems[packages.WORKSPACES_ROOT].endswith(
            f"cannot be listed (the system could not list it). {step}"), problems
    else:
        assert problems == {packages.NAME: f"Something named {WORKSPACE} is in the workspaces "
                                           "folder already. Choose a new name."}, problems
    assert "N3R6_CHECK_NAME" not in str(problems)
    armed["on"] = False
    if read == "root":
        assert packages.check_import(form, preview) == {}


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_an_export_plan_whose_second_listing_of_the_root_is_refused_says_it_never_not_listed(
        at_a, manager, monkeypatch, caplog, errno_name):
    """**N3 fix round 6, the same root at the export plan** (BACKLOG 122; probe 6's P6-3):
    `plan_export` finds the workspace by a listing of the root, then reads the workspace list
    for its item, and dropped that list's refusal (R1, `Listing.problem`): a root listing
    refused there said "Not trainable: it is not listed now." Now R1's words, as at the first
    listing; logged once; the next plan goes."""
    import errno
    import logging

    from src.api.services import packages
    from src.config import system_refusals
    from tests.fixtures.refused_reads import CLASSES

    world = at_a
    root = Path(world.root)
    real = Path.iterdir
    seen = {"n": 0, "armed": True}
    marker, refused = f"N3R6_PLAN_{errno_name}", CLASSES[errno_name]

    def lister(self):
        if seen["armed"] and Path(self) == root:
            seen["n"] += 1
            if seen["n"] == 2:
                raise OSError(getattr(errno, errno_name), marker, str(self))
        return real(self)

    monkeypatch.setattr(Path, "iterdir", lister)
    form = _form(world, name="ok")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        problems = packages.check_export(form)
    step = system_refusals.next_step(refused)
    words = problems.get(packages.WORKSPACE, "")
    assert words.startswith("The workspaces root ") and words.endswith(
        f"cannot be listed ({system_refusals.words(refused, 'list')}). {step}"), problems
    assert "not listed" not in words and marker not in words
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1
    seen["armed"] = False
    assert packages.check_export(form) == {}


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
                           "workspace", "runs", "sources", "include_results", "registry",
                           "results", "results_cause"}
    # A package without test results says nothing of them (I.3.5).
    assert (inputs["include_results"], inputs["registry"], inputs["results"],
            inputs["results_cause"]) == (False, None, [], None)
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


def test_f9_an_import_into_a_workspace_here_compares_its_run_places_at_the_start(
        world, made, drive, b, manager, monkeypatch):
    """Fix round 2 of the write rule, F9, through the service: the start compared the
    import's folders only, and its child, which the runner proves it started, keeps
    the places it was given, so a transfer folder mounted whole at ``<ws>/runs``
    would take the runs. The places the job writes below its folders (each new run's
    place in the workspace here) are compared in the start's one reading: refused,
    "Nothing was started."; without the mount, the job starts."""
    from src.api.services import packages
    from src.config import server_settings
    from tests.unit.test_write_rule import _SecondPath

    root, _sources = b
    package = _on(drive, made["model"])
    here = _same_dataset(world, root, "here").resolve()
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("a process started"))
    reached = []
    monkeypatch.setattr(manager, "_data_start_locked", lambda *a: reached.append(a[1]) or "")
    sha256 = packages.preview_import(package.name).item.manifest_sha256
    reuse = packages.ImportForm(package.name, sha256, None, "here")
    monkeypatch.setattr(server_settings, "os", _SecondPath({here / "runs": drive.resolve()}))
    result = packages.start_import(reuse)
    assert result["success"] is False, result
    assert f"lies inside, by another path, the transfer folder {drive.resolve()}" in \
        result["error"], result["error"]
    assert result["error"].endswith("Nothing was started.")
    assert reached == [] and not (here / "runs").exists()
    monkeypatch.setattr(server_settings, "os", os)
    assert packages.start_import(reuse)["success"]
    assert len(reached) == 1


# =============================================================================
# Lane Q5 (SPEC I.2.1, I.2.2, I.3.8): Models' two boxes, the lineage, the test
# results, and the drive's names
# =============================================================================
@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """Server A with its results registry: the disease child measured on the
    data version `LABEL` and registered (`package_world.measure`)."""
    return build_world(tmp_path_factory.mktemp("server-m"), tasks=("disease",), measured=True)


@pytest.fixture(scope="module")
def made_results(measured, tmp_path_factory):
    """The measured disease child's package, its test results carried."""
    drive = tmp_path_factory.mktemp("made-results")
    return export(measured, drive, name="fixture-results-20261202", task="disease",
                  results=True, job_id="package_export-20261202-000000-e2e2e2")


def _registry(monkeypatch, registry):
    """The results registry in effect (None: unset)."""
    if registry is None:
        monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    else:
        monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))


def _boxes(form, *, ancestors=True, results=False):
    from dataclasses import replace

    return replace(form, include_ancestors=ancestors, include_results=results)


def test_the_forms_refill_from_their_records_with_each_box_s_default():
    """I.2.1, I.3.8: a job recorded before the boxes existed refills Models'
    form with the runs it was trained from ticked (what it carried) and the
    test results unticked; only a recorded False unticks the first and only a
    recorded True ticks the second; the import's box likewise (owner question
    Q3, built to its recommendation: unticked unless ticked)."""
    from src.api.services import packages

    old = packages.ExportForm.from_inputs({"workspace": "w", "package": "p"})
    assert (old.include_ancestors, old.include_results) == (True, False)
    for ancestors, results, expected in ((False, True, (False, True)),
                                         (None, "yes", (True, False)),
                                         (0, 1, (True, False))):
        form = packages.ExportForm.from_inputs({"include_ancestors": ancestors,
                                                "include_results": results})
        assert (form.include_ancestors, form.include_results) == expected
    assert packages.ImportForm("p", "0" * 64, "w", None).include_results is False
    assert packages.ImportForm.from_inputs({}).include_results is False
    assert packages.ImportForm.from_inputs({"include_results": True}).include_results is True
    assert packages.ImportForm.from_inputs({"include_results": "true"}).include_results is False


def test_the_ancestors_box_moves_the_runs_it_was_trained_from_between_runs_and_lineage(
        at_a, made, manager, monkeypatch):
    """I.2.1, I.2.2: the plan holds the base apart (`ancestor_runs`, its
    files and bytes, logs included), whichever way the box is; unticked, the
    need drops by those bytes, the start passes the model's run alone and the
    base as ``--lineage`` (the generation a package that leaves it out
    states, `package_world.lineage_of`), and records the box; ticked, every
    run goes and there is no lineage."""
    from src.api.services import packages
    from src.kg.package_format import encode_lineage, read_manifest
    from tests.fixtures.package_world import lineage_of

    world = at_a
    form = _form(world)
    plan = packages.plan_export(form)
    base = run_dir(world, "base")
    files = list((base / "checkpoints").glob("*.pt"))
    logs = list((base / "logs").glob("*.json"))

    assert plan.ancestor_runs == ((LAYOUT, world.runs["base"]),)
    assert plan.ancestor_files == len(files)
    assert plan.ancestor_bytes == sum(path.stat().st_size for path in files + logs)
    assert plan.need_bytes(True, include_ancestors=False) == \
        plan.need_bytes(True) - plan.ancestor_bytes
    assert plan.lineage(True) == () and plan.beyond == ()
    expected = lineage_of(read_manifest(made["model"]))
    assert plan.lineage(False) == expected and len(expected) == 1

    calls = _recorded(manager, monkeypatch)
    alone = _boxes(form, ancestors=False)
    assert packages.check_export(alone, plan) == {}
    assert packages.start_export(alone)["success"]
    args, inputs = calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert [args[i + 1] for i, flag in enumerate(args) if flag == "--run"] == [
        f"{LAYOUT}/{world.runs['disease']}"]
    assert args[args.index("--lineage") + 1] == encode_lineage(expected)
    assert "--results" not in args and "--registry" not in args
    assert (inputs["runs"], inputs["include_ancestors"]) == (
        [f"{LAYOUT}/{world.runs['disease']}"], False)
    assert packages.ExportForm.from_inputs(inputs) == _as_recorded(alone, inputs)
    assert packages.start_export(form)["success"]
    assert "--lineage" not in calls[-1][1]["args"]


def test_the_lineage_goes_on_past_the_workspace_as_lineage_only(world, tmp_path, monkeypatch,
                                                                 manager):
    """I.2.2 step 2: the base in another listed workspace is no run of the
    package; it travels as a generation of the lineage whichever way the box
    is, with the workspace it is in, and the start passes it."""
    from src.api.services import packages

    mine = copy_world(world, tmp_path / "a")
    shutil.copytree(mine.workspace, mine.root / "other", symlinks=True)
    shutil.rmtree(run_dir(mine, "base"))
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)

    plan = packages.plan_export(_form(mine))

    assert plan.runs == ((LAYOUT, mine.runs["disease"]),) and plan.ancestor_runs == ()
    ((where, generation),) = plan.beyond
    assert (where, generation.layout, generation.run) == ("other", LAYOUT, mine.runs["base"])
    child = next(item for item in packages.server_lists.list_checkpoints(
        WORKSPACE).items if item.run == mine.runs["disease"] and item.filename == "last.pt")
    assert child.parent_sha256 in {sha256 for _file, sha256 in generation.checkpoints}
    assert generation.checkpoints[0][1] == child.parent_sha256, "the file it names comes first"
    assert plan.lineage(True) == plan.lineage(False) == (generation,)
    calls = _recorded(manager, monkeypatch)
    assert packages.start_export(_form(mine))["success"]
    assert "--lineage" in calls[-1][1]["args"]

    # I.2.2 step 3: with the other workspace gone, the base an import into
    # this workspace recorded (grey, I.4) and its own parent travel as
    # lineage, as the record keeps them, base first.
    from src.kg.package_format import IMPORT_RECORD_PREFIX, encode_import_record

    shutil.rmtree(mine.root / "other")
    grand = "20260901-000000_base_cccccc"

    def generation(run, sha256, parent):
        return {"layout": LAYOUT, "run": run, "task": None, "stage": "base",
                "operation": "new" if parent is None else "resume", "family_id": "fam-a",
                "dataset_fingerprint": None, "parent_run": parent and parent[1],
                "parent_sha256": parent and parent[0], "files": 1,
                "checkpoints": [{"file": "last.pt", "sha256": sha256}], "carried": False}

    job = "package_import-20261202-081000-a0a0a0"
    (mine.workspace / f"{IMPORT_RECORD_PREFIX}{job}.json").write_bytes(encode_import_record({
        "job_id": job, "imported_at": "2026-12-02T08:10:00Z",
        "package": {"name": "fixture-base-20261202", "manifest_sha256": "9" * 64,
                    "created_at": "2026-12-01T08:00:00Z", "revision": None},
        "workspace": "new", "fixture": "none", "runs": [], "sources": [],
        "lineage": [generation(grand, "e" * 64, None),
                    generation(mine.runs["base"], child.parent_sha256, ("e" * 64, grand))]}))
    grey = packages.plan_export(_form(mine))
    assert [(where, found.run) for where, found in grey.beyond] == [
        (None, grand), (None, mine.runs["base"])]
    assert grey.lineage(False) == tuple(found for _where, found in grey.beyond)


def test_a_lineage_longer_than_an_export_is_given_is_refused_in_words_before_it_starts(
        at_a, manager, monkeypatch):
    """I.2.4, Q3's open point: the start says `lineage_argument`'s refusal
    before anything starts (the check says it too, under ``ancestors``), so
    a lineage never meets Linux's limit on one argument."""
    import src.evaluation.package_transfer as transfer
    from src.api.services import packages

    world = at_a
    monkeypatch.setattr(transfer, "LINEAGE_ARGUMENT_MAX", 100)
    calls = _recorded(manager, monkeypatch)
    alone = _boxes(_form(world), ancestors=False)

    problems = packages.check_export(alone)

    assert set(problems) == {packages.ANCESTORS}
    assert problems[packages.ANCESTORS].startswith("The record of the runs it was trained from")
    assert problems[packages.ANCESTORS].endswith("Include the runs it was trained from, so they "
                                                 "travel as runs.")
    _refused_alike(packages.start_export, alone, problems)
    assert calls == []
    assert packages.check_export(_form(world)) == {}


def test_a_package_of_more_files_than_a_record_lists_is_refused(at_a, manager, monkeypatch,
                                                                tmp_path):
    """I.2.1: the files the package would list (the export's own count),
    counted for the boxes as they are, past `MAX_MEMBERS` (A.4)."""
    from src.api.services import packages
    from src.kg.package_format import read_manifest

    world = at_a
    form = _form(world)
    plan = packages.plan_export(form)
    count = plan._files(True, True, False)
    counted = tmp_path / "counted"
    counted.mkdir()
    assert count == len(read_manifest(export(world, counted, name="counted")).members)
    monkeypatch.setattr(packages, "MAX_MEMBERS", count - 1)
    assert packages.check_export(form, plan) == {packages.RESULTS: packages.TOO_MANY_FILES}
    monkeypatch.setattr(packages, "MAX_MEMBERS", count)
    assert packages.check_export(form, plan) == {}
    alone = plan._files(True, False, False)
    assert alone == count - plan.ancestor_files - len(list(
        (run_dir(world, "base") / "logs").glob("*.json")))
    monkeypatch.setattr(packages, "MAX_MEMBERS", alone)
    assert packages.check_export(form, plan) == {packages.RESULTS: packages.TOO_MANY_FILES}
    assert packages.check_export(_boxes(form, ancestors=False), plan) == {}


def test_the_plan_reads_no_registry_unless_the_results_box_is_ticked(measured, tmp_path,
                                                                      monkeypatch, manager):
    """I.2.1, I.7.2 item 5: unticked, `package_results` is never asked, the
    registry in effect or not; ticked, it is asked for the model's run and
    its ancestors apart (the numbers follow the ancestors box). Without a
    registry the box's cause is said whichever way it is, and is the
    check's problem only ticked; a registry the setting refuses, its own
    words."""
    from src.api.services import packages
    from src.evaluation import package_results

    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=measured.root, sources=measured.sources, transfer=drive)
    asked = []
    real = package_results.gather
    monkeypatch.setattr(package_results, "gather",
                        lambda registry, checkpoints, **kw: asked.append(sorted(checkpoints))
                        or real(registry, checkpoints, **kw))
    form = _form(measured)
    _registry(monkeypatch, measured.registry)

    plan = packages.plan_export(form)

    assert asked == [] and (plan.results, plan.results_cause) == (None, None)
    assert packages.check_export(form, plan) == {}
    ticked = packages.plan_export(_boxes(form, results=True))
    model = {item.sha256 for item in packages.server_lists.list_checkpoints(WORKSPACE).items
             if item.run == measured.runs["disease"]}
    base = {item.sha256 for item in packages.server_lists.list_checkpoints(WORKSPACE).items
            if item.run == measured.runs["base"]}
    assert asked == [sorted(model), sorted(base)]
    assert ticked.results is not None and ticked.results_cause is None

    asked.clear()
    _registry(monkeypatch, None)
    unset = packages.plan_export(_boxes(form, results=True))
    assert asked == [] and (unset.results, unset.results_cause) == (None,
                                                                    packages.NEEDS_REGISTRY)
    assert packages.check_export(_boxes(form, results=True), unset) == {
        packages.RESULTS: packages.NEEDS_REGISTRY}
    assert packages.check_export(form) == {}
    _registry(monkeypatch, tmp_path / "no-such-registry")
    refused = packages.check_export(_boxes(form, results=True))
    assert set(refused) == {packages.RESULTS} and "SHEPHERD_REGISTRY" in refused[
        packages.RESULTS]
    assert asked == []


def test_the_results_box_counts_what_would_go_and_a_reused_plan_never_under_counts(
        measured, tmp_path, monkeypatch, manager):
    """I.2.1, I.2.3: ticked, the disease child's one kept report and the
    data version it was measured on, their bytes and files, the same either
    way of the ancestors box (the report is the model's own run's); the need
    and the files grow by them. A plan made without the results, reused for
    a form that asks for them, is made again (the NF-1 rule): its check
    never says less than the start refuses with. The start passes
    ``--results --registry`` and records the box and the registry."""
    from src.api.services import packages
    from src.utils.file_modes import size_words
    from tests.fixtures.package_world import LABEL, kept_reports

    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=measured.root, sources=measured.sources, transfer=drive)
    _registry(monkeypatch, measured.registry)
    form = _form(measured)
    with_results = _boxes(form, results=True)

    plan = packages.plan_export(with_results)

    (run,) = kept_reports(measured).values()
    report = sum(path.stat().st_size for path in run.iterdir()
                 if path.name in ("report.json", "ranks.json", "scores.bin"))
    version = run.parent.parent
    carried = plan.results[True]
    assert (carried.reports, carried.versions, carried.staying) == (
        1, 1, {"unchecked": 0, "not_kept": 0})
    assert plan.results[False] == carried
    assert carried.size_bytes > report and version.name == LABEL
    assert plan.need_bytes(True, include_results=True) == \
        plan.need_bytes(True) + carried.size_bytes
    assert plan._files(True, True, True) == plan._files(True, True, False) + carried.files

    without = packages.plan_export(form)
    need = plan.need_bytes(True, include_results=True)
    real = shutil.disk_usage
    monkeypatch.setattr(packages.shutil, "disk_usage",
                        lambda path: real(path)._replace(free=need - 1))
    problems = {packages.SPACE: f"Needs {size_words(need)} free there, "
                                f"{size_words(need - 1)} is free."}
    assert packages.check_export(with_results, without) == problems
    assert packages.check_export(form, without) == {}
    _refused_alike(packages.start_export, with_results, problems)
    monkeypatch.setattr(packages.shutil, "disk_usage", real)

    calls = _recorded(manager, monkeypatch)
    assert packages.start_export(form)["success"]
    args, inputs = calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert "--results" not in args and "--registry" not in args, "unticked, though one is set"
    assert (inputs["include_results"], inputs["registry"]) == (False, None)
    assert packages.start_export(with_results)["success"]
    args, inputs = calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert args[args.index("--results") + 1:args.index("--results") + 3] == [
        "--registry", str(measured.registry.resolve())]
    assert (inputs["include_results"], inputs["registry"]) == (
        True, str(measured.registry.resolve()))
    assert packages.ExportForm.from_inputs(inputs) == _as_recorded(with_results, inputs)
    assert calls[-1][1]["owned_paths"] == [drive.resolve() / ".incoming"
                                           / calls[-1][1]["job_id"]]


def test_best_weights_in_the_parent_run_are_said_by_the_listing_and_the_plan(
        world, tmp_path, monkeypatch, manager):
    """I.2.1 (PK2-UX-3): a continued run whose best epoch came before it
    continued names its parent's file as its best weights; the listing reads
    the run that holds them (`CheckpointItem.best_weights_run`) and the plan
    says it (`best_weights_in`), the base, which the ancestors box can leave
    out, with the file's name in it (`best_weights_file`, the owner's D3 of
    2026-12-06: the form names the file and the run). A file whose best
    weights are its own run's names none."""
    import torch

    from src.api.services import packages, server_lists
    from src.utils.checkpoint_io import write_checkpoint

    mine = copy_world(world, tmp_path / "a")
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    base_last = run_dir(mine, "base") / "checkpoints" / "last.pt"
    last = run_dir(mine, "disease") / "checkpoints" / "last.pt"
    plain = packages.plan_export(_form(mine))
    assert (plain.best_weights_in, plain.best_weights_file) == (None, None)
    payload = torch.load(last, map_location="cpu", weights_only=True)
    payload["callbacks"]["best_weights_source"] = {
        "kind": "file", "file": f"../../{mine.runs['base']}/checkpoints/last.pt",
        "sha256": sha(base_last)}
    write_checkpoint(payload, last)

    listed = {(item.run, item.filename): item
              for item in server_lists.list_checkpoints(WORKSPACE).items}
    assert listed[(mine.runs["disease"], "last.pt")].best_weights_run == \
        f"{LAYOUT}/{mine.runs['base']}"
    assert listed[(mine.runs["disease"], "last.pt")].best_weights_file == "last.pt"
    assert (listed[(mine.runs["base"], "last.pt")].best_weights_run,
            listed[(mine.runs["base"], "last.pt")].best_weights_file) == (None, None)
    plan = packages.plan_export(_form(mine))
    assert plan.best_weights_in == (LAYOUT, mine.runs["base"])
    assert plan.best_weights_file == "last.pt"
    assert plan.best_weights_in in plan.ancestor_runs
    # The chosen file's stage, as its record says it: which continuations the form names (the
    # review of ce5406a: a fine-tuned model is no Fine-tune's parent).
    assert plain.stage == plan.stage == "finetune"


def test_a_model_whose_best_weights_stay_here_is_never_continued_from_other_weights_there(
        world, tmp_path, monkeypatch, manager):
    """The owner's D3 of 2026-12-06: a model whose best weights are in a run left out may go
    (the form names the file and the run, `package_panel.best_weights_line`), and on the
    server that imports it nothing takes their place. Written by the real export without
    that run (its lineage only) and read by the real import into server B: there Continue of
    the model is refused in the job runner's own preview (what the Training page's Check
    shows, `run_plan._locate_best_weights`), naming the file its record names and where it is
    not, never planned from the model's own weights or another file; Branch of it plans from
    its own weights, the best weights never looked for. (Fine-tune reads its base's own
    weights, `train_model.read_finetune_parent`; the one reader of best weights is
    Continue's, `train_model.plan_from_parent`, bound to the recorded digest.)"""
    import torch

    import src.utils.run_plan as run_plan
    from src.api.services import packages
    from src.evaluation.package_transfer import ImportRequest, import_package
    from src.utils.checkpoint_io import write_checkpoint
    from tests.fixtures.package_world import record_sha

    mine = copy_world(world, tmp_path / "a")
    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=mine.root, sources=mine.sources, transfer=drive)
    base_last = run_dir(mine, "base") / "checkpoints" / "last.pt"
    last = run_dir(mine, "disease") / "checkpoints" / "last.pt"
    named = f"../../{mine.runs['base']}/checkpoints/last.pt"
    payload = torch.load(last, map_location="cpu", weights_only=True)
    payload["callbacks"]["best_weights_source"] = {"kind": "file", "file": named,
                                                   "sha256": sha(base_last)}
    write_checkpoint(payload, last)
    plan = packages.plan_export(_form(mine))
    assert (plan.best_weights_in, plan.best_weights_file) == (
        (LAYOUT, mine.runs["base"]), "last.pt")
    package = export(mine, drive, name="fixture-disease-20261206", sources=False,
                     runs=((LAYOUT, mine.runs["disease"]),),
                     model=(LAYOUT, mine.runs["disease"], "last.pt", sha(last)),
                     lineage=plan.lineage(False))

    root = tmp_path / "b" / "workspaces"
    root.mkdir(parents=True)
    _serve(monkeypatch, root=root, transfer=drive)
    import_package(ImportRequest(package_dir=package, manifest_sha256=record_sha(package),
                                 device=os.stat(drive).st_dev, workspaces_root=root,
                                 name=WORKSPACE, into=None, sources_dir=None,
                                 job_id="package_import-20261206-000000-d3d3d3"), progress=None)
    there = root / WORKSPACE / "runs" / LAYOUT
    assert sorted(path.name for path in there.iterdir()) == [mine.runs["disease"]]
    model = there / mine.runs["disease"] / "checkpoints" / "last.pt"
    assert sha(model) == sha(last)

    # Continue (a finished run, so Extra epochs): refused by the file it names, nothing planned.
    preview = manager.preview_continuation(str(model), device="cpu", extend_epochs=1,
                                           expected_sha256=sha(model))
    assert preview["ok"] is False, preview
    assert f"names {named} as early stopping's best weights, and it is not at" in \
        preview["reason"], preview
    # Branch: planned from the model's own weights; the best weights are never looked for.
    with monkeypatch.context() as patched:
        patched.setattr(run_plan, "_locate_best_weights",
                        lambda *a, **k: pytest.fail("a branch looked for the best weights"))
        branch = manager.preview_branch(str(model), device="cpu", expected_sha256=sha(model))
    assert branch["ok"] is True and branch["mode"] == "branch", branch


def _mountinfo_field(path) -> str:
    """`path` as the kernel writes it in a field of ``/proc/self/mountinfo`` (`show_mountinfo`,
    `mangle` with " \\t\\n\\\\"): a space, a tab, a newline and a backslash each as a backslash
    and three octal digits, every other character as it is. The synthetic mount lists below
    write every path through it, so a test folder whose path holds a space reads as the
    kernel's would (Codex's PK-T1, 2026-12-06: an unescaped ``tmp_path`` split its line)."""
    return "".join(f"\\{ord(char):03o}" if char in " \t\n\\" else char for char in str(path))


def test_folder_facts_name_the_drive_and_the_folder_never_by_path(drive, monkeypatch, tmp_path):
    """Owner question PKM-07, built to its recommendation: the drive's name
    is its mount point's last part (a desktop names an automount after its
    volume label), read from the kernel's list of mounts by one reader
    (`_mount_point`: the longest mount point the folder is at or under, the
    kernel's octal escapes undone); on the server's own disk, none. The
    folder's own name is said too."""
    from src.api.services import packages

    stick = tmp_path / "media" / "shep" / "MY STICK"
    folder = stick / "shepherd"
    folder.mkdir(parents=True)
    escaped = _mountinfo_field(stick)
    assert "\\040" in escaped
    mounts = tmp_path / "mountinfo"
    mounts.write_text(
        "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
        f"40 22 8:17 / {_mountinfo_field(tmp_path)} rw shared:2 - ext4 /dev/sdb1 rw\n"
        f"41 40 8:33 / {escaped} rw,nosuid shared:3 - vfat /dev/sdc1 rw\n"
        f"42 41 8:33 / {_mountinfo_field(folder / 'inner')} rw - vfat /dev/sdc1 rw\n"
        "short line\n")

    assert packages._mount_point(folder, mounts) == stick
    assert packages._mount_point(stick, mounts) == stick
    assert packages._mount_point(tmp_path / "elsewhere", mounts) == tmp_path
    assert packages._mount_point(folder, tmp_path / "missing") is None

    monkeypatch.setattr(packages, "_MOUNTINFO", mounts)
    root = tmp_path / "workspaces"
    root.mkdir()
    _serve(monkeypatch, root=root, transfer=folder)
    monkeypatch.setattr(packages, "own_disk", lambda transfer_dir, root_dir: False)
    facts = packages.folder_facts(folder)
    assert (facts.drive_name, facts.folder_name) == ("MY STICK", "shepherd")
    monkeypatch.setattr(packages, "own_disk", lambda transfer_dir, root_dir: True)
    facts = packages.folder_facts(folder)
    assert (facts.drive_name, facts.folder_name, facts.own_disk) == (None, "shepherd", True)

    # Review Q5-R3: the kernel escapes a newline only, so a volume label (or a
    # mount's source) holding another line break, a carriage return among
    # them, splits no line: the drive is found by its own mount point, and
    # no later field is read as one.
    for brk in (" ", "\x85", "\x0c", "\r"):
        label = tmp_path / "media" / "u" / f"A{brk}B"
        (label / "transfer").mkdir(parents=True)
        victim = tmp_path / f"victim{ord(brk)}"
        (victim / "transfer").mkdir(parents=True)
        odd = tmp_path / f"mountinfo-{ord(brk)}"
        odd.write_bytes(
            ("22 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
             f"50 22 8:49 / {_mountinfo_field(label)} rw - vfat /dev/sdd1 rw\n"
             f"51 22 0:60 / /mnt/x{brk}y rw - fuse.z {_mountinfo_field(victim)} rw\n").encode())
        assert packages._mount_point(label / "transfer", odd) == label
        assert packages._mount_point(victim / "transfer", odd) == Path("/")


def test_the_preview_names_each_test_results_model_by_the_checkpoint_its_report_names(
        measured, made_results, drive, b, monkeypatch, tmp_path):
    """The owner's D1 of 2026-12-06: the import form names which test results it would add,
    each by its model, so the preview carries each result's model (`results_models`, by
    ``label/run_id``): the run and file of the carried checkpoint its report names by digest,
    from the record alone, whether or not a registry here could add it."""
    from src.api.services import packages
    from src.kg.package_format import read_manifest
    from tests.fixtures.package_world import LABEL

    package = _on(drive, made_results)
    (report,) = read_manifest(package).results.reports
    model = run_dir(measured, "disease") / "checkpoints" / "last.pt"
    assert report.checkpoint_sha256 == sha(model)
    named = {f"{LABEL}/{report.run_id}": (LAYOUT, measured.runs["disease"], "last.pt")}
    _registry(monkeypatch, None)
    assert packages.preview_import(package.name).results_models == named
    registry = tmp_path / "registry-d1"
    registry.mkdir()
    _registry(monkeypatch, registry)
    preview = packages.preview_import(package.name)
    assert preview.results == ((LABEL, report.run_id, "to_add"),)
    assert preview.results_models == named


def test_the_preview_says_what_this_registry_would_do_with_the_test_results(
        measured, made_results, drive, b, manager, monkeypatch, tmp_path):
    """I.3.5, I.3.8: no registry set, every result not added with one cause;
    one the setting refuses, or one the service cannot write, "cannot be
    used"; an empty one, each result and version to add, and the bytes the
    import stages there to check every result it carries (each member under
    ``results/``, added or not, review Q2-R4); not the room for that staging
    and `MIN_FREE_BYTES`, the to-add ones not added with the job's words."""
    import src.evaluation.package_results as package_results
    from src.api.services import packages
    from src.kg.package_format import read_manifest
    from src.kg.workspace_build import MIN_FREE_BYTES
    from src.utils.file_modes import size_words
    from tests.fixtures.package_world import LABEL

    package = _on(drive, made_results)
    manifest = read_manifest(package)
    (report,) = manifest.results.reports
    staged = sum(member.size for member in manifest.members
                 if member.path.startswith("results/"))
    none_added = ((LABEL, report.run_id, "not_added"),)

    _registry(monkeypatch, None)
    unset = packages.preview_import(package.name)
    assert (unset.results, unset.results_versions, unset.results_cause, unset.results_bytes) == (
        none_added, ((LABEL, "not_added"),), packages.NO_REGISTRY_HERE, 0)
    _registry(monkeypatch, tmp_path / "no-such-registry")
    assert packages.preview_import(package.name).results_cause == packages.REGISTRY_UNUSABLE

    registry = tmp_path / "registry-b"
    registry.mkdir()
    _registry(monkeypatch, registry)
    with monkeypatch.context() as patched:
        real = os.access
        patched.setattr(os, "access", lambda path, mode: Path(path) != registry.resolve()
                        and real(path, mode))
        assert packages.preview_import(package.name).results_cause == packages.REGISTRY_UNUSABLE

    preview = packages.preview_import(package.name)
    assert (preview.results, preview.results_versions, preview.results_cause,
            preview.results_causes) == (((LABEL, report.run_id, "to_add"),),
                                        ((LABEL, "to_add"),), None, {})
    assert preview.results_bytes == staged
    assert preview.lineage_grey == 0 and preview.best_weights_in is None

    monkeypatch.setattr(package_results, "_free_bytes",
                        lambda root: staged + MIN_FREE_BYTES - 1)
    short = packages.preview_import(package.name)
    assert short.results == none_added and short.results_versions == ((LABEL, "not_added"),)
    assert short.results_cause == packages.RESULTS_NO_SPACE.format(
        need=size_words(staged + MIN_FREE_BYTES), free=size_words(staged + MIN_FREE_BYTES - 1))


def test_the_no_space_words_are_the_job_s():
    """The import's cause when the registry has not the room the check needs
    is the job's own sentence (`package_results`), restated by the service
    without its full stop: the four causes a page says after "Test results
    not added: " are clauses of one form, lowercase with no stop of their
    own (review Q5-RB-5)."""
    from src.api.services import packages
    from src.evaluation import package_results

    assert packages.RESULTS_NO_SPACE + "." == package_results._NO_SPACE
    from src.evaluation.package_transfer import REGISTRY_UNUSABLE

    assert packages.REGISTRY_UNUSABLE == REGISTRY_UNUSABLE
    for cause in (packages.NO_REGISTRY_HERE, packages.REGISTRY_UNUSABLE,
                  packages.RESULTS_NO_SPACE.format(need="2.0 GB", free="1.0 GB"),
                  packages.RESULTS_LEFT_OUT):
        assert cause == cause.strip() and cause[0].islower(), cause
        assert not cause.endswith((".", "?", "!")), cause


def test_the_listing_says_how_many_test_results_a_package_carries(made, made_results, drive,
                                                                    monkeypatch):
    """Review Q5-RB-1 (I.6.3's Holds column, "…, test results, sources"):
    each listed package says from its record how many test results it
    carries, none for a package that carries none, with the revision and
    local-changes flag its record states (Q5-RB-2), so a page draws each
    row without a preview."""
    from src.api.services import packages
    from src.kg.package_format import read_manifest

    _serve(monkeypatch, transfer=drive)
    with_results, without = _on(drive, made_results), _on(drive, made["model"])

    listed = {item.name: item for item in packages.server_lists.list_packages().items}

    for package, count in ((with_results, 1), (without, 0)):
        manifest = read_manifest(package)
        assert (listed[package.name].results, listed[package.name].revision,
                listed[package.name].dirty) == (count, manifest.revision, manifest.dirty)

    # Its kept reports are counted, not its data versions: a record stating
    # two reports on its one version lists two.
    from dataclasses import replace

    import src.kg.package_format as package_format

    real = package_format.scan_package

    def scan(entry):
        found = real(entry)
        results = found.manifest.results
        (report,) = results.reports
        twice = replace(results, reports=(report, replace(report, run_id="another-run")))
        return replace(found, manifest=replace(found.manifest, results=twice))

    monkeypatch.setattr(package_format, "scan_package", scan)
    item, _scan = packages.server_lists.judge_package(with_results)
    assert (item.results, len(read_manifest(with_results).results.versions)) == (2, 1)


def _only_results_new(measured, made_results, drive, b, monkeypatch, registry):
    """B holding A's dataset as ``here`` with both runs, the fixture and every
    source: only the package's test results are new. `registry` the results
    registry in effect (None: unset). The package's folder on the drive."""
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    root, sources = b
    here = _same_dataset(measured, root, "here")
    for task in ("base", "disease"):
        shutil.copytree(run_dir(measured, task),
                        here / RUNS_DIRNAME / LAYOUT / measured.runs[task])
    shutil.rmtree(sources)
    shutil.copytree(measured.sources, sources)
    _registry(monkeypatch, registry)
    return _on(drive, made_results)


def test_new_test_results_are_something_to_add_only_while_the_box_is_ticked(
        measured, made_results, drive, b, manager, monkeypatch, tmp_path):
    """I.3.8: the same dataset here with both runs, the fixture and every
    source: only the test results are new. Ticked, the package is importable
    (`adds_nothing` False); unticked, everything in it is here already, and
    the start refuses."""
    from src.api.services import packages

    registry = tmp_path / "registry-b"
    registry.mkdir()
    package = _only_results_new(measured, made_results, drive, b, monkeypatch, registry)

    preview = packages.preview_import(package.name)

    assert preview.nothing_to_add is True
    assert {state for _label, _run, state in preview.results} == {"to_add"}
    assert (preview.adds_nothing(True), preview.adds_nothing(False)) == (False, True)
    sha256 = preview.item.manifest_sha256
    ticked = packages.ImportForm(package.name, sha256, None, "here", include_results=True)
    unticked = packages.ImportForm(package.name, sha256, None, "here")
    assert packages.check_import(ticked, preview) == {}
    problems = {packages.HERE: packages.EVERYTHING_HERE}
    assert packages.check_import(unticked, preview) == problems
    calls = _recorded(manager, monkeypatch)
    _refused_alike(packages.start_import, unticked, problems)
    assert packages.start_import(ticked)["success"] and len(calls) == 1


@pytest.mark.parametrize("why", ["no_registry", "unusable", "no_space", "other_version"])
def test_test_results_that_cannot_be_added_are_refused_by_their_cause_never_as_here(
        why, measured, made_results, drive, b, manager, monkeypatch, tmp_path):
    """Reviews Q5-R2 and Q5-RB-3 (§C.4, I.3.5): only the test results are
    new and, ticked, none can be added: no results registry set, one that
    cannot be used, not the room its check needs, or a data version of the
    label here holding other data. The import adds nothing and is refused in
    words saying why its test results cannot be added (the one cause, else
    the result's own), not that everything is here; the start refuses
    alike. Unticked, or with every result here already, everything in it is
    here already."""
    from dataclasses import replace

    import src.evaluation.package_results as package_results
    from src.api.services import packages
    from src.kg.workspace_build import MIN_FREE_BYTES
    from src.utils.file_modes import size_words
    from tests.fixtures.package_world import LABEL

    registry = tmp_path / "registry-b"
    registry.mkdir()
    package = _only_results_new(
        measured, made_results, drive, b, monkeypatch,
        {"no_registry": None, "unusable": tmp_path / "no-such-registry"}.get(why, registry))
    if why == "no_space":
        monkeypatch.setattr(package_results, "_free_bytes", lambda root: 0)
    if why == "other_version":
        (registry / "versions" / LABEL).mkdir(parents=True)

    preview = packages.preview_import(package.name)

    assert preview.nothing_to_add is True
    assert {state for _label, _run, state in preview.results} == {"not_added"}
    cause = {"no_registry": packages.NO_REGISTRY_HERE, "unusable": packages.REGISTRY_UNUSABLE,
             "no_space": packages.RESULTS_NO_SPACE.format(
                 need=size_words(preview.results_bytes + MIN_FREE_BYTES), free=size_words(0)),
             "other_version": package_results._OTHER_DATA.format(label=LABEL)}[why]
    assert (preview.results_cause or preview.results_causes[LABEL]) == cause
    sha256 = preview.item.manifest_sha256
    ticked = packages.ImportForm(package.name, sha256, None, "here", include_results=True)
    problems = {packages.HERE: packages._sentence(f"{packages.NOTHING_ELSE_HERE}: {cause}")}
    assert packages.check_import(ticked, preview) == problems
    assert problems[packages.HERE] != packages.EVERYTHING_HERE
    calls = _recorded(manager, monkeypatch)
    _refused_alike(packages.start_import, ticked, problems)
    assert calls == []

    everything = {packages.HERE: packages.EVERYTHING_HERE}
    assert packages.check_import(replace(ticked, include_results=False), preview) == everything
    here = replace(preview, results=tuple((label, run_id, "already_here")
                                          for label, run_id, _state in preview.results))
    assert packages.check_import(ticked, here) == everything


def test_an_import_adds_the_test_results_only_with_its_box_ticked(
        measured, made_results, drive, b, manager, monkeypatch, tmp_path):
    """I.3.5, I.3.8: ticked, with a usable registry, the start passes
    ``--registry``, owns ``<registry>/.incoming/<job_id>`` (the runner's
    rule admits it) and records the box, the registry, each result's state
    and no cause; unticked, no registry is passed or owned, and the cause is
    "left out on import"; ticked with no registry set, none is passed and
    the cause is the preview's."""
    from src.api.services import packages
    from src.api.services.training_manager import _owned_path_problem
    from tests.fixtures.package_world import LABEL

    registry = tmp_path / "registry-b"
    registry.mkdir()
    _registry(monkeypatch, registry)
    package = _on(drive, made_results)
    calls = _recorded(manager, monkeypatch)
    sha256 = packages.preview_import(package.name).item.manifest_sha256
    run_id = packages.preview_import(package.name).results[0][1]
    ticked = packages.ImportForm(package.name, sha256, WORKSPACE, None, include_results=True)

    assert packages.start_import(ticked)["success"]
    job_id, args, inputs = calls[-1][1]["job_id"], calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert args[args.index("--registry") + 1] == str(registry.resolve())
    owned = calls[-1][1]["owned_paths"]
    assert owned[-1] == registry.resolve() / ".incoming" / job_id
    for path in owned:
        assert _owned_path_problem(path, job_id, inputs) is None
    assert (inputs["include_results"], inputs["registry"], inputs["results"],
            inputs["results_cause"]) == (
        True, str(registry.resolve()), [{"label": LABEL, "run_id": run_id, "state": "to_add"}],
        None)
    assert packages.ImportForm.from_inputs(inputs) == ticked

    unticked = packages.ImportForm(package.name, sha256, WORKSPACE, None)
    assert packages.start_import(unticked)["success"]
    args, inputs = calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert "--registry" not in args
    assert not any(str(path).startswith(str(registry.resolve()))
                   for path in calls[-1][1]["owned_paths"])
    assert (inputs["include_results"], inputs["registry"], inputs["results_cause"]) == (
        False, None, packages.RESULTS_LEFT_OUT)
    assert packages.ImportForm.from_inputs(inputs) == unticked

    _registry(monkeypatch, None)
    assert packages.start_import(ticked)["success"]
    args, inputs = calls[-1][1]["args"], calls[-1][1]["inputs"]
    assert "--registry" not in args
    assert (inputs["registry"], inputs["results_cause"]) == (None, packages.NO_REGISTRY_HERE)


def test_the_preview_counts_the_generations_of_its_lineage_no_workspace_here_holds(
        world, made, drive, b, manager, monkeypatch, tmp_path):
    """I.3.8: a package that left the base out carries it as lineage; no
    listed workspace here holds it (grey there: 1), and a workspace holding
    a run of its name with one of its files does (0). A package carrying
    every run has none."""
    from src.api.services import packages
    from src.kg.package_format import read_manifest
    from src.utils.checkpoint_paths import RUNS_DIRNAME
    from tests.fixtures.package_world import lineage_of

    root, _sources = b
    lineage = lineage_of(read_manifest(made["model"]))
    elsewhere = tmp_path / "alone-drive"
    elsewhere.mkdir()
    alone = export(world, elsewhere, name="fixture-alone-20261202", task="disease",
                   runs=((LAYOUT, world.runs["disease"]),), lineage=lineage,
                   job_id="package_export-20261202-000000-e3e3e3")
    package = _on(drive, alone)
    full = _on(drive, made["model"])

    assert packages.preview_import(package.name).lineage_grey == 1
    assert packages.preview_import(full.name).lineage_grey == 0
    holder = _same_dataset(world, root, "holder")
    shutil.copytree(run_dir(world, "base"),
                    holder / RUNS_DIRNAME / LAYOUT / world.runs["base"])
    assert packages.preview_import(package.name).lineage_grey == 0


def test_the_preview_says_where_a_continued_model_s_best_weights_are(tmp_path, monkeypatch):
    """Mockup change 24 (PKM-14): for a model whose record says it continued
    a run, its one file is read from the drive, bound to its listed digest,
    weights only, for where its best weights are; that run and the file's
    name in it (the owner's D3, the review of ce5406a: the import names the
    file as the export does), when the package neither carries it nor the
    workspace it goes into holds that file. Any other model's file is never
    opened; one not as listed, or larger than a preview reads, says
    nothing."""
    from src.api.services import packages
    from src.kg.package_format import CheckpointEntry, Manifest, Member, RunEntry
    from src.utils.checkpoint_io import write_checkpoint
    from tests.unit import test_task_first_selection as bundles

    pytest.importorskip("torch")
    base, child = "20261001-000000_base_aaaaaa", "20261002-000000_disease_bbbbbb"
    package = tmp_path / "pkg"
    model = package / "runs" / LAYOUT / child / "checkpoints" / "last.pt"
    model.parent.mkdir(parents=True)
    weights_sha = "d" * 64
    digest = write_checkpoint({"checkpoint_kind": "training_state", "callbacks": {
        "best_weights_source": {"kind": "file", "file": f"../../{base}/checkpoints/model-01.pt",
                                "sha256": weights_sha}}}, model)

    def manifest(operation="resume", runs=(), sha256=digest):
        entry = CheckpointEntry("last.pt", sha256, "finetune", "disease", operation, "fam",
                                base, "e" * 64)
        return Manifest(
            created_at="2026-12-02T08:00:00Z", contents="model", revision=None, dirty=None,
            exporter_job_id="package_export-20261202-080000-a0a0a0", workspace_name="w",
            fingerprint="f" * 64, gene_fixture=False, built_at=None,
            model=(LAYOUT, child, "last.pt", sha256),
            runs=(RunEntry(LAYOUT, child, "model", (entry,)), *runs), sources=(),
            members=(Member(f"runs/{LAYOUT}/{child}/checkpoints/last.pt",
                            model.stat().st_size, sha256),),
            lineage=(), results=None)

    read = []
    import src.utils.checkpoint_io as checkpoint_io

    real = checkpoint_io.read_checkpoint
    monkeypatch.setattr(checkpoint_io, "read_checkpoint",
                        lambda *a, **k: read.append(a[0]) or real(*a, **k))
    assert packages._best_weights_here(manifest(), package, None, None) == (LAYOUT, base,
                                                                             "model-01.pt")
    assert read == [model]
    carried = RunEntry(LAYOUT, base, "ancestor", (CheckpointEntry(
        "model-01.pt", weights_sha, "base", None, "new", "fam", None, None),))
    assert packages._best_weights_here(manifest(runs=(carried,)), package, None, None) is None
    read.clear()
    assert packages._best_weights_here(manifest("finetune"), package, None, None) is None
    assert read == []
    assert packages._best_weights_here(manifest(sha256="0" * 64), package, None, None) is None
    monkeypatch.setattr(packages, "_PREVIEW_READ_MAX", model.stat().st_size - 1)
    assert packages._best_weights_here(manifest(), package, None, None) is None
    monkeypatch.setattr(packages, "_PREVIEW_READ_MAX", 1 << 30)

    root = tmp_path / "root"
    held = bundles._put(root / "here", LAYOUT, base, bundles._record_payload(), 100,
                        name="model-01.pt")
    environ = {"SHEPHERD_WORKSPACES_ROOT": str(root)}
    assert packages._best_weights_here(manifest(), package, "here", environ) == (
        LAYOUT, base, "model-01.pt")
    held_sha = sha(held)
    write_checkpoint({"checkpoint_kind": "training_state", "callbacks": {
        "best_weights_source": {"kind": "file", "file": f"../../{base}/checkpoints/model-01.pt",
                                "sha256": held_sha}}}, model)
    digest = sha(model)
    assert packages._best_weights_here(manifest(sha256=digest), package, "here",
                                       environ) is None


def test_a_generation_names_the_files_the_run_under_it_names_first():
    """I.1.2: a run left out is stated with the files the run under it names
    as its parent first (whatever their names), then ``last.pt``, then the
    rest by name, at most `LINEAGE_FILES_MAX`; a file not read is counted,
    never listed; its words are its file on the chain's."""
    from src.api.services import packages, server_lists
    from src.kg.package_format import LINEAGE_FILES_MAX

    def item(name, sha):
        return server_lists.CheckpointItem(
            workspace="w", architecture=LAYOUT, run="base", filename=name, sha256=sha,
            size_bytes=1, checkpoint_kind=None, epoch=None, validation=None,
            dataset_fingerprint="f" * 64, trained_on_this_dataset=True, problem=None,
            record="model", learning_stage="base", operation="new", family_id="fam")

    run = [item(f"model-{n:02d}.pt", f"{n:064x}") for n in range(20)]
    run += [item("last.pt", "a" * 64), item("torn.pt", None)]
    generation = packages._generation(run, run[17], {f"{17:064x}", f"{18:064x}"})

    assert generation.files == len(run) and len(generation.checkpoints) == LINEAGE_FILES_MAX
    assert [file for file, _sha in generation.checkpoints[:4]] == [
        "model-17.pt", "model-18.pt", "last.pt", "model-00.pt"]
    assert "torn.pt" not in dict(generation.checkpoints)
    assert (generation.run, generation.stage, generation.dataset_fingerprint) == (
        "base", "base", "f" * 64)


def test_the_results_follow_the_ancestors_box(measured, tmp_path, monkeypatch, manager):
    """I.2.3: the model's run's test results and its ancestors' are read
    apart (`package_results.gather` once each, here answering one report
    of 7 bytes per checkpoint), so the plan says what goes either way of the
    ancestors box: unticked, the model's run's alone; ticked, both; and the
    bytes the form needs follow the box."""
    from types import SimpleNamespace

    from src.api.services import packages
    from src.evaluation import package_results

    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=measured.root, sources=measured.sources, transfer=drive)
    _registry(monkeypatch, measured.registry)

    def gather(registry, checkpoints, **kw):
        return SimpleNamespace(
            copies=[SimpleNamespace(checkpoint_sha256=sha256, path=f"results/{sha256}", size=7)
                    for sha256 in checkpoints],
            results=SimpleNamespace(reports=tuple(checkpoints)),
            bytes_by_checkpoint={sha256: 7 for sha256 in checkpoints},
            staying={"unchecked": 0, "not_kept": 0})

    monkeypatch.setattr(package_results, "gather", gather)
    plan = packages.plan_export(_boxes(_form(measured), results=True))

    listed = packages.server_lists.list_checkpoints(WORKSPACE).items
    model = sum(1 for item in listed if item.run == measured.runs["disease"] and item.sha256)
    base = sum(1 for item in listed if item.run == measured.runs["base"] and item.sha256)
    assert model and base
    assert (plan.results[False].reports, plan.results[True].reports) == (model, model + base)
    assert plan.total_bytes(True, False, True) - plan.total_bytes(True, False) == 7 * model
    assert plan.total_bytes(True, True, True) - plan.total_bytes(True, True) == \
        7 * (model + base)


def test_a_refusal_of_the_ancestors_results_is_a_problem_only_while_they_go(
        measured, tmp_path, monkeypatch, manager):
    """Review Q5-R1 (I.2.3): a refusal of the ancestors' test results alone
    (here, a data version only the base was measured on that a drive cannot
    hold) is the results box's problem only with the ancestors box ticked;
    unticked, the model's own results go and the export starts with them,
    as its job gathers only the checkpoints it carries. A refusal of the
    model's own run's results is the problem either way."""
    from src.api.services import packages
    from src.evaluation import package_results

    drive = tmp_path / "drive"
    drive.mkdir()
    _serve(monkeypatch, root=measured.root, sources=measured.sources, transfer=drive)
    _registry(monkeypatch, measured.registry)
    listed = packages.server_lists.list_checkpoints(WORKSPACE).items
    digests = {task: {item.sha256 for item in listed if item.run == measured.runs[task]
                      and item.sha256} for task in ("base", "disease")}
    words = "The data version demo. has a name a drive cannot hold. Leave out its test results."
    refusing = set(digests["base"])
    real = package_results.gather

    def gather(registry, checkpoints, **kw):
        if refusing & set(checkpoints):
            raise package_results.ResultsRefused(words)
        return real(registry, checkpoints, **kw)

    monkeypatch.setattr(package_results, "gather", gather)
    form = _form(measured)
    alone, whole = _boxes(form, ancestors=False, results=True), _boxes(form, results=True)

    plan = packages.plan_export(whole)

    assert plan.results_cause is None and set(plan.results) == {False}
    assert (plan.results_cause_for(False), plan.results_cause_for(True)) == (None, words)
    assert plan.results[False].reports == 1
    assert plan.need_bytes(True, False, True) == \
        plan.need_bytes(True, False) + plan.results[False].size_bytes
    assert packages.check_export(alone, plan) == {}
    assert packages.check_export(whole, plan) == {packages.RESULTS: words}
    calls = _recorded(manager, monkeypatch)
    _refused_alike(packages.start_export, whole, {packages.RESULTS: words})
    assert packages.start_export(alone)["success"] and len(calls) == 1
    assert "--results" in calls[-1][1]["args"]

    refusing.clear()
    refusing.update(digests["disease"])
    own = packages.plan_export(whole)
    assert (own.results, own.results_cause) == (None, words)
    for box in (alone, whole):
        assert packages.check_export(box, own) == {packages.RESULTS: words}


def test_results_measured_on_one_version_count_it_once_whichever_runs_go():
    """I.2.3: the model's run's and its ancestors' results apart, joined for
    the ticked ancestors box: a data version both were measured on goes
    once; what stays is summed by cause."""
    from src.api.services import packages

    own = packages._Found(1, 100, 2, {"v": (50, 3)}, {"unchecked": 1, "not_kept": 0})
    theirs = packages._Found(2, 200, 4, {"v": (50, 3), "w": (10, 2)},
                             {"unchecked": 0, "not_kept": 2})
    both = packages._carried(own, theirs)
    assert (both.reports, both.versions, both.size_bytes, both.files) == (3, 2, 360, 11)
    assert both.staying == {"unchecked": 1, "not_kept": 2}
    alone = packages._carried(own)
    assert (alone.reports, alone.versions, alone.size_bytes, alone.files) == (1, 1, 150, 5)
