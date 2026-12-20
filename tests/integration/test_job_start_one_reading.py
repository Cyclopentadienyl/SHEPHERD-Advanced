"""A data job takes one reading of the settings when it starts.

The review of `88bbccd` (DS-R2, 2026-12-01; INTERFACE_SPEC §2.1's snapshot
rule): a build read the workspaces folder and the source files folder, then
each chosen file's folder again, before the job runner took its slot; an Apply
of both folders landing between two of those reads made one build take MONDO
from the old source files folder and the rest from the new, record the old
folder, and publish under the old workspaces folder, while Apply answered
"applied". A Get read its source files folder, then its import-folder file, its
URLs and a sent file's folder, each again.

These tests drive the real services, the real settings writer and Apply
(`data_locations.save_and_apply`, under the runner's lock), the real job runner
and the real children. The only hook is the test's own: an Apply made between
two of the job's reads (in another thread, as a second request is), so the
crossing happens every time.

Module: tests/integration/test_job_start_one_reading.py
"""
from __future__ import annotations

import shutil
import sys
import threading
import time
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
#: The path flags a build job named its files by until KG K01 (2026-12-20); never in its command line now.
FLAGS = {"mondo": "--mondo-path", "hpo": "--hpo-path", "phenotype_hpoa": "--phenotype-hpoa-path",
         "genes_to_phenotype": "--genes-to-phenotype-path"}


def _apply(values):
    """`data_locations.save_and_apply(values)` from another thread (a second
    request's, as the Settings page's Apply is), waited for: its answer."""
    from src.api.services import data_locations

    answer = {}
    thread = threading.Thread(target=lambda: answer.update(
        outcome=data_locations.save_and_apply(values)))
    thread.start()
    thread.join(60)
    assert "outcome" in answer, "the Apply did not answer"
    return answer["outcome"]


def _wait(manager, job_id: str, seconds: float = 180.0) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        status = manager.job_status(job_id)
        if status is not None and status["status"] in ENDED:
            return status
        assert time.monotonic() < deadline, f"the job did not end: {status}"
        time.sleep(0.1)


@pytest.fixture
def generations(tmp_path, monkeypatch):
    """Two generations of the data locations, each a workspaces folder and a
    source files folder, set through the saved settings file only (no start-up
    setting, which an Apply would not change), with the four fixture files
    kept in generation A's source store and the same store copied to B; A is
    applied. One runner of the test's own behind the services and Apply."""
    import src.api.services.training_manager as tm
    from src.api.services import data_locations, source_acquisition, workspace_builds
    from src.config.deployment_settings import KEY_SOURCES_DIR, KEY_WORKSPACES_ROOT
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy

    for variable in ("SHEPHERD_WORKSPACES_ROOT", "SHEPHERD_SOURCES_DIR", "SHEPHERD_INTAKE_DIR"):
        monkeypatch.delenv(variable, raising=False)
    folders = {}
    for name in ("a", "b"):
        folders[name] = {"workspaces": tmp_path / f"workspaces-{name}",
                         "sources": tmp_path / f"sources-{name}"}
        folders[name]["workspaces"].mkdir()
    folders["a"]["sources"].mkdir()
    picked = tmp_path / "picked"
    picked.mkdir()
    items = []
    for role, name in FILES.items():
        shutil.copyfile(FIXTURE / name, picked / name)
        items.append(AcquireItem(role=role, method="server_file", path=picked / name))
    kept = acquire(folders["a"]["sources"], items, job_id="sources-20261201-000000-abcdef",
                   policy=DestinationPolicy())
    assert all(result.kept for result in kept), kept
    shutil.copytree(folders["a"]["sources"], folders["b"]["sources"])
    digests = {entry.role: entry.sha256
               for entry in source_store.list_store(folders["a"]["sources"])}

    manager = tm.TrainingManager()
    for module in (data_locations, workspace_builds, source_acquisition):
        monkeypatch.setattr(module, "training_manager", manager)

    def values(name):
        return {KEY_WORKSPACES_ROOT: str(folders[name]["workspaces"]),
                KEY_SOURCES_DIR: str(folders[name]["sources"])}

    first = data_locations.save_and_apply(values("a"))
    assert first.save.saved and first.apply.applied and not first.apply.pending, first
    yield {"folders": folders, "values": values, "digests": digests, "manager": manager,
           "picked": picked}
    for job in list(manager._last.values()):
        if job.process is not None and job.process.poll() is None:
            job.process.kill()
            job.process.wait(timeout=30)
        job.done.wait(30)


def _captured(manager, monkeypatch):
    """Each `start_data_job` call's keywords, recorded on the way through to the
    runner (the job's command line beside what its record keeps)."""
    calls = []
    real = manager.start_data_job

    def recording(kind, **kwargs):
        calls.append(kwargs)
        return real(kind, **kwargs)

    monkeypatch.setattr(manager, "start_data_job", recording)
    return calls


def _arg(args, flag):
    return args[args.index(flag) + 1]


def test_a_build_with_an_apply_between_two_of_its_reads_takes_one_generation(
        generations, monkeypatch):
    """The reviewer's repro (`repro_review.py`, ``mixed_roots``) as a
    regression: the Apply lands after the build's first file was resolved. It
    is answered "applied" (nothing held the data slot then), so the build that
    starts takes generation B, every folder and file of it, records exactly
    what its command line holds, and publishes under B's workspaces folder.
    Before the fix it took MONDO from A, the rest from B, recorded A and
    published under A. *KG K01 (2026-12-20): the command line names the files by
    the reading's source files folder and their digests (``--sources-dir``,
    ``--source``: `workspace_builds.build_job_args`), which the child resolves
    in that folder; the record keeps each file's path as before.*"""
    from src.api.services import server_lists, workspace_builds

    manager, folders = generations["manager"], generations["folders"]
    answers = []
    real = server_lists.resolve_source
    calls = []

    def resolving(role, digest, environ=None, **kwargs):
        calls.append(role)
        if len(calls) == 2:
            answers.append(_apply(generations["values"]("b")))
        return real(role, digest, environ=environ, **kwargs)

    monkeypatch.setattr(server_lists, "resolve_source", resolving)
    starts = _captured(manager, monkeypatch)
    form = workspace_builds.BuildForm("fresh", generations["digests"], feature_dim=64,
                                      num_train=200, num_val=50, val_disease_fraction=0.2)
    started = workspace_builds.start_build(form)

    assert started["success"], started
    (answer,) = answers
    assert answer.apply.applied and not answer.apply.pending, answer
    inputs, args = starts[-1]["inputs"], starts[-1]["args"]
    b = folders["b"]
    assert inputs["workspaces_root"] == str(b["workspaces"])
    assert inputs["sources_dir"] == str(b["sources"])
    assert _arg(args, "--sources-dir") == inputs["sources_dir"]
    named = [args[i + 1] for i, arg in enumerate(args) if arg == "--source"]
    assert named == [f"{role}={generations['digests'][role]}" for role in FLAGS], args
    for role, flag in FLAGS.items():
        assert Path(inputs["files"][role]).parent.parent.parent == b["sources"], (role, inputs)
        assert flag not in args and "--expect-sha256" not in args, (role, args)
    assert _arg(args, "--workspace") == str(b["workspaces"] / "fresh")
    assert manager.job_status(started["job_id"])["inputs"] == inputs

    # While the build holds the data slot, an Apply of either folder waits.
    back = _apply(generations["values"]("a"))
    status = _wait(manager, started["job_id"])
    assert back.apply.pending and not back.apply.applied, back
    assert set(back.apply.pending_reasons) >= {"workspaces_root", "sources_dir"}

    assert status["status"] == "completed", status
    assert (b["workspaces"] / "fresh" / "split_manifest.json").is_file()
    assert not (folders["a"]["workspaces"] / "fresh").exists()


def test_a_get_with_an_apply_between_two_of_its_reads_keeps_its_file_where_apply_said(
        generations, monkeypatch):
    """A Get read its source files folder, then its import-folder file (and its
    URLs, and a sent file's folder) again. An Apply of the source files folder
    landing between them was answered "applied", and the job kept its file in
    the old folder, which it also recorded. Now it takes the folder applied."""
    from src.api.services import server_lists, source_acquisition
    from src.api.services.source_acquisition import RequestItem
    from src.config.deployment_settings import KEY_INTAKE_DIR
    from src.kg import source_store

    manager, folders = generations["manager"], generations["folders"]
    for name in ("a", "b"):
        shutil.rmtree(folders[name]["sources"])
        folders[name]["sources"].mkdir()
    from src.api.services import data_locations

    assert data_locations.save_and_apply(
        {KEY_INTAKE_DIR: str(generations["picked"])}).apply.applied
    answers = []
    real = server_lists.resolve_intake_file

    def resolving(name, *, environ=None, kind="cases"):
        if not answers:
            answers.append(_apply(generations["values"]("b")))
        return real(name, environ=environ, kind=kind)

    monkeypatch.setattr(server_lists, "resolve_intake_file", resolving)
    starts = _captured(manager, monkeypatch)
    started = source_acquisition.start([RequestItem("hpo", "server_file", intake_name="hp.obo")])

    assert started["success"], started
    (answer,) = answers
    assert answer.apply.applied and not answer.apply.pending, answer
    inputs, args = starts[-1]["inputs"], starts[-1]["args"]
    assert inputs["sources_dir"] == str(folders["b"]["sources"])
    assert _arg(args, "--sources-dir") == inputs["sources_dir"]
    assert _wait(manager, started["job_id"])["status"] == "completed"
    assert [e.role for e in source_store.list_store(folders["b"]["sources"])] == ["hpo"]
    assert source_store.list_store(folders["a"]["sources"]) == []
