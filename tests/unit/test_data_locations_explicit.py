"""No entry point reads the repository's data/ unless it is named (DLU, 2026-12-09).

The owner's and Codex's consensus of 2026-12-09: one explicit set of data
locations, the shared settings (`src.config.server_settings`), for the GUI,
HTTP, the command lines and the background jobs; a missing setting or file is
said plainly and never read from another place. Each test below pins one
implicit repository default that was removed, and fails on 4f634d2:

- `scripts/train_model.py` with no workspace named read
  ``data/workspaces/default`` under the current directory: with a workspace
  there it trained on it and wrote its run into it, whatever folder Settings
  named (it never created a workspace); without one it was refused for the
  missing split_manifest.json. A run now names its workspace (``--workspace``
  in the folder in effect, or ``--data-dir``), and an explicitly named old one
  still trains.
- `TrainConfig.data_dir` and its field spec defaulted to that directory.
- The job runner read an empty ``data_dir`` (HTTP accepts ``""``) as the
  repository's data/workspaces/default; the reload route as its current
  directory.
- `scripts/build_knowledge_graph.py`'s ``--external-dir`` defaulted to the
  repository's data/external/. A source file is now named by ``--source
  ROLE=SHA256`` (the stored file, found by the lookup the Datasets build
  uses), by its path flag, or by an explicit ``--external-dir``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO / "scripts" / "train_model.py"
BUILD = REPO / "scripts" / "build_knowledge_graph.py"
FIXTURE = REPO / "tests" / "fixtures" / "sources"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
NUMBERS = ["--generate-samples", "--num-train", "200", "--num-val", "50",
           "--val-disease-fraction", "0.2", "--sample-seed", "42", "--feature-dim", "64"]

sys.path.insert(0, str(REPO / "scripts"))


def _run(script: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    done = subprocess.run([sys.executable, str(script), *args], cwd=cwd, capture_output=True,
                          text=True, timeout=600)
    done.output = done.stdout + done.stderr
    return done


def _train(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return _run(TRAIN, cwd, "--stage", "base", "--epochs", "1", "--device", "cpu", *args)


def _tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.fixture(scope="module")
def base_workspace(tmp_path_factory):
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPO))
    from tests.fixtures.base_workspace import write_base_workspace

    return write_base_workspace(tmp_path_factory.mktemp("base"))


# --------------------------------------------------------------------------- training CLI
def test_a_run_that_names_no_workspace_is_refused_and_leaves_the_old_default_alone(
        base_workspace, tmp_path):
    """The owner's added fact: with no workspace named, train_model.py read
    ``data/workspaces/default`` under its current directory, so a workspace
    left there was trained on and written into. Now it is refused before
    anything is read, and that directory is untouched."""
    planted = tmp_path / "data" / "workspaces" / "default"
    shutil.copytree(base_workspace, planted)
    before = _tree(planted)
    done = _train(tmp_path)
    assert done.returncode == 1, done.output[-3000:]
    assert "A run names its workspace: --workspace NAME" in done.output
    assert "Nothing was written." in done.output
    assert _tree(planted) == before, "the old default was read and written"


def test_a_workspace_named_is_the_one_in_the_workspaces_folder_in_effect(
        base_workspace, tmp_path, monkeypatch):
    """``--workspace NAME`` is the workspace the server lists under that name in
    the folder in effect (here the variable's), found by the server's own
    lookup; the run is written there and nothing under the current directory."""
    root = tmp_path / "root"
    shutil.copytree(base_workspace, root / "ws1")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    done = _train(cwd, "--workspace", "ws1")
    assert done.returncode == 0, done.output[-3000:]
    assert len(list((root / "ws1" / "runs").glob("*/*"))) == 1
    assert _tree(cwd) == []


def test_an_old_workspace_named_by_its_path_still_trains(base_workspace, tmp_path):
    """Compatibility (consensus item 4): an old workspace named explicitly,
    relative to the current directory as before, is trained on as before."""
    planted = tmp_path / "data" / "workspaces" / "default"
    shutil.copytree(base_workspace, planted)
    done = _train(tmp_path, "--data-dir", "data/workspaces/default")
    assert done.returncode == 0, done.output[-3000:]
    assert len(list((planted / "runs").glob("*/*"))) == 1


def test_the_workspace_flags_refuse_in_plain_words(tmp_path, monkeypatch):
    """A name the folder does not list, a name and a path together, no folder
    in effect, and nothing named: each refused, by its own words."""
    import train_model

    root = tmp_path / "root"
    (root / "ws1").mkdir(parents=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    cases = [([], r"A run names its workspace: --workspace NAME"),
             (["--workspace", "nope"], r"--workspace: 'nope' is not a workspace the server lists"),
             (["--workspace", "ws1", "--data-dir", str(root / "ws1")],
              r"name the workspace twice"),
             (["--data-dir", ""], r"A run names its workspace")]
    for argv, words in cases:
        monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", *argv])
        with pytest.raises(ValueError, match=words):
            train_model.load_config_with_explicit(train_model.parse_args())
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--workspace", "ws1"])
    with pytest.raises(ValueError, match=r"--workspace: .*workspaces folder"):
        train_model.load_config_with_explicit(train_model.parse_args())
    monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--workspace", "ws1"])
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    config, explicit = train_model.load_config_with_explicit(train_model.parse_args())
    assert Path(config.data_dir) == (root / "ws1").resolve() and "data_dir" in explicit


def test_the_training_settings_have_no_workspace_default():
    import train_model

    from src.config import training_fields

    assert train_model.TrainConfig().data_dir == ""
    assert training_fields.by_name("data_dir").default == ""


# --------------------------------------------------------------------------- HTTP and jobs
def test_the_job_runner_refuses_a_start_that_names_no_workspace(monkeypatch):
    """An empty ``data_dir`` (the HTTP request's field accepts one) is refused
    by every start, not read as the repository's data/workspaces/default."""
    from src.api.services import training_manager as tm

    with pytest.raises(ValueError, match="names no workspace"):
        tm.TrainingManager.workspace_path("")
    monkeypatch.setattr(tm.TrainingManager, "_spawn_locked",
                        lambda *a, **k: pytest.fail("a start without a workspace spawned"))
    manager = tm.TrainingManager()
    for data_dir in ("", "  "):
        out = manager.start_training({"data_dir": data_dir, "learning_stage": "base"})
        assert not out["success"] and "names no workspace (data_dir)" in out["error"], out
        assert out["error"].endswith("Nothing was started.")
    out = manager.start_finetune(tm.FinetuneInputs(data_dir="", finetune_from="x.pt",
                                                   tasks=("disease",)))
    assert not out["success"] and "names no workspace (data_dir)" in out["error"], out
    assert manager.get_checkpoints("") == []


def test_a_reload_that_names_no_workspace_is_refused():
    pytest.importorskip("fastapi")
    from src.api.routes.pipeline import PipelineReloadRequest, _reload

    out = _reload(PipelineReloadRequest(data_dir="", task="disease"), None)
    assert not out.success and out.message.startswith(
        "The request names no workspace (data_dir), and none is assumed."), out.message


# --------------------------------------------------------------------------- KG build CLI
@pytest.fixture
def store(tmp_path, monkeypatch):
    """The four fixture files kept in a source files folder in effect (its
    variable), by the real acquisition, with their digests."""
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy

    sources, intake = tmp_path / "sources", tmp_path / "picked"
    sources.mkdir()
    intake.mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    items = []
    for role, name in FILES.items():
        shutil.copyfile(FIXTURE / name, intake / name)
        items.append(AcquireItem(role=role, method="server_file", path=intake / name))
    results = acquire(sources, items, job_id="sources-20261209-000000-abcdef",
                      policy=DestinationPolicy())
    assert all(result.kept for result in results), results
    return {entry.role: entry.sha256 for entry in source_store.list_store(sources)}


def _contract(workspace: Path) -> dict:
    manifest = json.loads((workspace / "split_manifest.json").read_text())
    record = json.loads((workspace / "kg.provenance.json").read_text())
    return {"artifacts": manifest["artifacts"], "allocation": manifest["allocation"],
            "sources": sorted((e["role"], e["digest"]) for e in record["sources"])}


def test_the_build_reads_no_annotation_folder_it_is_not_given(tmp_path):
    """``--external-dir`` defaulted to data/external/ under the current
    directory: files left there were built from. Now an annotation file named
    by nothing is refused, and nothing is published."""
    old = tmp_path / "data" / "external"
    old.mkdir(parents=True)
    for role in ("phenotype_hpoa", "genes_to_phenotype"):
        shutil.copyfile(FIXTURE / FILES[role], old / FILES[role])
    done = _run(BUILD, tmp_path, "--workspace", str(tmp_path / "ws"),
                "--mondo-path", str(FIXTURE / FILES["mondo"]),
                "--hpo-path", str(FIXTURE / FILES["hpo"]), *NUMBERS)
    assert done.returncode == 1, done.output[-3000:]
    assert "No phenotype.hpoa or genes_to_phenotype.txt is named, and no folder is assumed" \
        in done.output
    assert not (tmp_path / "ws").exists()


def test_a_build_by_source_digest_is_the_build_of_those_stored_files(store, tmp_path):
    """``--source ROLE=SHA256`` reaches each file through the store's lookup
    (the one the Datasets build uses) and reads it against that digest: the
    workspace is the one built from the same files named by path."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    sources = [arg for role, digest in store.items() for arg in ("--source", f"{role}={digest}")]
    done = _run(BUILD, cwd, "--workspace", str(tmp_path / "by-source"), *sources, *NUMBERS)
    assert done.returncode == 0, done.output[-3000:]
    from src.api.services.server_lists import resolve_source

    paths = []
    for role, flag in (("mondo", "--mondo-path"), ("hpo", "--hpo-path"),
                       ("phenotype_hpoa", "--phenotype-hpoa-path"),
                       ("genes_to_phenotype", "--genes-to-phenotype-path")):
        paths += [flag, str(resolve_source(role, store[role]))]
    done = _run(BUILD, cwd, "--workspace", str(tmp_path / "by-path"), *paths, *NUMBERS)
    assert done.returncode == 0, done.output[-3000:]
    assert _contract(tmp_path / "by-source") == _contract(tmp_path / "by-path")
    assert dict(_contract(tmp_path / "by-source")["sources"]) == store
    assert _tree(cwd) == []


def test_the_source_flags_refuse_in_plain_words(store, tmp_path, monkeypatch):
    from build_knowledge_graph import _named_files

    def args(**given):
        values = dict(source=[], expect_sha256=[], external_dir=None, mondo_path=None,
                      hpo_path=None, phenotype_hpoa_path=None, genes_to_phenotype_path=None)
        values.update(given)
        return argparse.Namespace(**values)

    every = [f"{role}={digest}" for role, digest in store.items()]
    paths, expected = _named_files(args(source=every))
    assert expected == store and all(Path(paths[role]).is_file() for role in FILES)
    other = "0" * 64
    for given, words in (
            (dict(source=[f"mondo={other}"]), r"--source mondo: .*Nothing was read"),
            (dict(source=every, mondo_path="m.obo"), r"name the mondo file twice"),
            (dict(source=every, expect_sha256=[f"hpo={other}"]), r"name two digests"),
            (dict(source=["mondo=x"]), r"--source 'mondo=x' is not ROLE=HEX")):
        with pytest.raises(SystemExit, match=words):
            _named_files(args(**given))
    monkeypatch.delenv("SHEPHERD_SOURCES_DIR")
    with pytest.raises(SystemExit, match=r"--source mondo: .*source files folder"):
        _named_files(args(source=[every[0]]))


# --------------------------------------------------------------------------- setup texts
def test_the_setup_next_steps_and_the_deployment_config_name_no_repository_data_folder():
    """deploy.sh and deploy.cmd told the user to make the repository's
    data/workspaces the Workspaces folder and to build from data/external;
    configs/deployment.yaml named data/workspaces/ and data/workspaces/default
    as keys nothing read. Now the next steps suggest ~/SHEPHERD-data, and the
    config names no repository data folder (its README may still be named)."""
    import re

    import yaml

    for name in ("deploy.sh", "deploy.cmd"):
        text = (REPO / name).read_text(encoding="utf-8").replace("\\", "/")
        found = re.findall(r"(?<![\w-])data/(?:workspaces|external)(?!/README\.md)\S*", text)
        assert found == [], (name, found)
        assert "SHEPHERD-data/workspaces" in text, name
    paths = yaml.safe_load((REPO / "configs" / "deployment.yaml").read_text())["paths"]
    assert not [key for key, value in paths.items()
                if isinstance(value, str) and value.startswith("data/")], paths
