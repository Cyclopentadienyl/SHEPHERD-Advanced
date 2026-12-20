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

Round 2 (the acceptance's observations on 949acb0; each test below fails
there):

- O1: a command line's folder flag left out is the folder the one setting
  gives, read as the server reads it (`server_settings.command_folder`: the
  SHEPHERD_* variable, else the saved account settings); nothing set is
  refused, naming the setting and the flag. At 949acb0 acquire_sources.py,
  import_cohort.py, measure_scorer.py, export_package.py and
  import_package.py required the folder by flag, and export_results.py a
  source. A folder of the four kept outside the repository, named by flag,
  is held to that rule too. measure_scorer.py and import_cohort.py name
  their workspace as train_model.py does (`server_lists.command_workspace`).
- O2: build_knowledge_graph.py --workspace NAME (a bare name) is a new
  workspace in the workspaces folder in effect, where Build workspace puts
  one (`workspace_builds.new_workspace_target`), as train_model.py
  --workspace NAME then trains it; at 949acb0 it was a path under the
  current directory. A path stays a path.
- O3: the guides' setup steps ran ``python scripts/build_knowledge_graph.py``
  with no argument (refused) and, in the zh guide, scripts that do not
  exist; they now give the build deploy.sh prints. The build's refusal of a
  missing source file pointed at data/external/README.md; it now names the
  source files folder, the flags and the guide section.
"""
from __future__ import annotations

import argparse
import json
import os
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
    paths, expected, named_by, receipts = _named_files(args(source=every))
    assert expected == store and all(Path(paths[role]).is_file() for role in FILES)
    # KG K01 (2026-12-20): each named ``store``, with its receipt and the receipt's file name.
    assert named_by == dict.fromkeys(FILES, "store")
    assert {role: [(r["method"], r["name"].startswith("receipt-")) for r in found]
            for role, found in receipts.items()} == {role: [("server_file", True)] for role in FILES}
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


# =========================================================================== round 2
# O1 (acceptance of 949acb0): a command line whose folder flag is left out reads
# the one setting, as the server does; nothing set is refused, naming both.
ACQUIRE = REPO / "scripts" / "acquire_sources.py"
#: The data location variables; a test of the saved settings removes each.
LOCATION_VARIABLES = ("SHEPHERD_WORKSPACES_ROOT", "SHEPHERD_REGISTRY", "SHEPHERD_INTAKE_DIR",
                      "SHEPHERD_SOURCES_DIR", "SHEPHERD_TRANSFER_DIR")
#: Each data location's key and its folder's suggested name under SHEPHERD-data.
FOLDERS = {"workspaces_root": "workspaces", "registry": "registry", "intake_dir": "import",
           "sources_dir": "sources", "transfer_dir": "transfer"}


def _no_location_variables(monkeypatch) -> None:
    for variable in LOCATION_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """The five data folders saved and applied in Settings › Data locations by
    the dashboard's own writer (`settings_store`), and no SHEPHERD_* location
    variable: what a shell of the service's account reads. Resolved, by key."""
    return _save_folders(tmp_path / "SHEPHERD-data", monkeypatch)


def _save_folders(root: Path, monkeypatch) -> dict:
    """`saved`'s folders, made under `root` (a name with a space, say)."""
    from src.utils import settings_store

    _no_location_variables(monkeypatch)
    folders = {key: root / name for key, name in FOLDERS.items()}
    for folder in folders.values():
        folder.mkdir(parents=True)
    outcome = settings_store.save({key: str(folder) for key, folder in folders.items()})
    assert outcome.saved, outcome.message
    applied = settings_store.apply_saved()
    assert applied.applied and not applied.pending, applied.message
    return {key: folder.resolve() for key, folder in folders.items()}


def test_acquire_sources_without_its_flag_keeps_the_file_in_the_saved_folder(saved, tmp_path):
    """At 949acb0 ``--sources-dir`` was required (argparse, exit 2) although
    the folder is saved in Settings: a command line user copied it by hand.
    Now the folder left out is the one in effect, read as the server reads it,
    and the file is kept there; nothing is written under the current directory."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    done = _run(ACQUIRE, cwd, f"hpo={FIXTURE / FILES['hpo']}")
    assert done.returncode == 0, done.output[-3000:]
    from src.kg import source_store

    assert [entry.role for entry in source_store.list_store(saved["sources_dir"])] == ["hpo"]
    assert _tree(cwd) == []


def test_a_command_with_no_folder_named_and_none_set_is_refused_naming_both(tmp_path,
                                                                             monkeypatch):
    """Nothing set and no flag: refused, the words naming the setting (where
    to choose it) and the flag; no folder is assumed and nothing is done."""
    _no_location_variables(monkeypatch)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    done = _run(ACQUIRE, cwd, f"hpo={FIXTURE / FILES['hpo']}")
    assert done.returncode == 2, done.output[-3000:]
    assert ("No source files folder is set, and --sources-dir is not given. Name the folder "
            "with --sources-dir DIR, or choose it in Settings › Data locations") in done.output
    assert "No folder is assumed. Nothing was done." in done.output
    assert _tree(cwd) == []

    import export_package
    import import_package

    args = export_package._parser().parse_args(
        ["--device", "1", "--name", "p", "--contents", "workspace", "--workspace-dir",
         str(cwd), "--workspace-name", "w", "--fingerprint", "a" * 64, "--job-id", "j"])
    with pytest.raises(export_package.UsageError,
                       match=r"No transfer folder is set, and --transfer-dir is not given"):
        export_package._request(args)
    args = import_package._parser().parse_args(
        ["--package-dir", str(cwd), "--manifest-sha256", "a" * 64, "--name", "w",
         "--job-id", "j"])
    with pytest.raises(import_package.UsageError,
                       match=r"No workspaces folder is set, and --workspaces-root is not given"):
        import_package._request(args)


@pytest.mark.parametrize("data_root", ["SHEPHERD-data", "SHEPHERD data"])
def test_import_cohort_takes_the_saved_registry_and_names_its_workspace(data_root, tmp_path,
                                                                        monkeypatch):
    """``--registry`` left out is the results registry in effect; the
    workspace is named as train_model.py names one (``--workspace NAME`` in the
    workspaces folder in effect, or ``--data-dir PATH``). The commit command
    printed names both folders as the preview read them, each one argument
    of a POSIX shell, with a space in its path or without (B5, 2026-12-15:
    the words are compared as the shell parses them, since the command quotes
    a path with a space, which an unquoted comparison read as a failure)."""
    import shlex

    import import_cohort

    saved = _save_folders(tmp_path / data_root, monkeypatch)
    (saved["workspaces_root"] / "ws1").mkdir()
    argv = ["--kind", "generated", "--label", "gen-val", "--role", "val"]
    args = import_cohort.parse_args([*argv, "--workspace", "ws1"])
    import_cohort._named_locations(args)
    assert (args.registry, args.data_dir) == (saved["registry"], saved["workspaces_root"] / "ws1")
    words = shlex.split(import_cohort._commit_command(args, "0" * 16))
    at = words.index("--registry")
    assert words[at:at + 4] == ["--registry", str(saved["registry"]), "--data-dir",
                                str(saved["workspaces_root"] / "ws1")], words
    for given, words in (([], r"An import names its workspace: --workspace NAME"),
                         (["--workspace", "ws1", "--data-dir", "x"], r"name the workspace twice"),
                         (["--workspace", "nope"], r"--workspace: 'nope' is not a workspace")):
        with pytest.raises(ValueError, match=words):
            import_cohort._named_locations(import_cohort.parse_args([*argv, *given]))
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(saved["intake_dir"] / "none.json"))
    with pytest.raises(ValueError, match=r"No results registry is set, and --registry is not"):
        import_cohort._named_locations(import_cohort.parse_args([*argv, "--data-dir", "x"]))


def test_measure_scorer_names_its_workspace_and_measures_in_the_saved_registry(saved,
                                                                               capsys):
    """measure_scorer.py names its workspace as train_model.py does, and a
    ``--cohort`` run with no ``--registry`` measures in the results registry in
    effect, the only one it may measure in. Neither workspace, or both: refused
    (exit 1) before the device is resolved or anything is read."""
    import measure_scorer

    (saved["workspaces_root"] / "ws1").mkdir()
    base = ["--mode", "disease", "--checkpoint", "c.pt", "--cohort", "v1"]
    args = measure_scorer.parse_args([*base, "--workspace", "ws1"])
    assert measure_scorer._named_workspace(args) == saved["workspaces_root"] / "ws1"
    assert measure_scorer._refuse_another_registry(args) == saved["registry"]
    for given, words in (([], "A measurement names its workspace: --workspace NAME"),
                         (["--workspace", "ws1", "--data-dir", "d"], "name the workspace twice")):
        assert measure_scorer._run_as_program([*base, *given, "--device", "cpu"]) == 1
        err = capsys.readouterr().err
        assert words in err and "Nothing was" in err, err


def test_measure_scorer_with_no_registry_named_or_set_is_refused_naming_both(tmp_path,
                                                                            monkeypatch):
    _no_location_variables(monkeypatch)
    import measure_scorer

    args = measure_scorer.parse_args(["--mode", "disease", "--checkpoint", "c.pt", "--cohort",
                                      "v1", "--data-dir", str(tmp_path)])
    with pytest.raises(ValueError, match=r"No results registry is set, and --registry is not "
                                         r"given\. Name the folder with --registry DIR"):
        measure_scorer._refuse_another_registry(args)


def test_the_package_commands_by_hand_take_the_saved_folders(saved):
    """export_package.py and import_package.py required every folder by flag
    (at 949acb0); the service still passes each, and by hand a folder left
    out is the one in effect: the transfer folder, the source files folder
    with ``--source``, the registry with ``--results``, the workspace listed
    as ``--workspace-name``, the workspaces folder of an import. An import's
    ``--sources-dir`` and ``--registry`` left out still add nothing."""
    import export_package
    import import_package

    (saved["workspaces_root"] / "ws1").mkdir()
    args = export_package._parser().parse_args(
        ["--device", "1", "--name", "p", "--contents", "workspace", "--workspace-name", "ws1",
         "--fingerprint", "a" * 64, "--source", f"hpo={'b' * 64}", "--results",
         "--job-id", "package_export-1"])
    request = export_package._request(args)
    assert (request.transfer_dir, request.workspace_dir, request.sources_dir,
            request.registry) == (saved["transfer_dir"], saved["workspaces_root"] / "ws1",
                                  saved["sources_dir"], saved["registry"])
    args = import_package._parser().parse_args(
        ["--package-dir", str(saved["transfer_dir"] / "p"), "--manifest-sha256", "a" * 64,
         "--name", "w", "--job-id", "package_import-1"])
    request = import_package._request(args)
    assert (request.workspaces_root, request.sources_dir, request.registry) == \
        (saved["workspaces_root"], None, None)


def test_export_results_with_no_source_named_reads_the_deployments_own(saved, tmp_path,
                                                                       monkeypatch, capsys):
    """At 949acb0 an export that named no source was a usage error; it now
    reads the deployment's own workspaces folder and results registry, as the
    Results segment does (`results.deployment_sources`). Nothing set: refused,
    naming the settings and the flags."""
    import export_results

    from src.config import server_settings

    read = []
    real = export_results.results.query

    def query(sources):
        sources = tuple(sources)
        read.extend((source.name, server_settings.workspaces_root(source.environ).value,
                     server_settings.cohort_registry(source.environ).value)
                    for source in sources)
        return real(sources)

    monkeypatch.setattr(export_results.results, "query", query)
    out = tmp_path / "out.json"
    assert export_results.main(["--format", "json", "--output", str(out)]) == 0
    assert read == [("deployment", saved["workspaces_root"], saved["registry"])]
    assert json.loads(out.read_text())["rows"] == []
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit) as refused:
        export_results.main(["--format", "json"])
    assert refused.value.code == 2
    assert export_results.NO_SOURCE in capsys.readouterr().err


def test_a_named_folder_of_the_four_inside_the_repository_is_refused_as_on_the_server(
        tmp_path, monkeypatch):
    """The registry, import, source files and transfer folders are kept
    outside the repository (`check_operator_directory`); a folder named by a
    command's flag is held to the same rule, as the server holds its own. At
    949acb0 ``acquire_sources.py --sources-dir`` and ``export_package.py
    --transfer-dir`` inside the repository were taken. The workspaces folder
    may be inside it, named on purpose (the owner's addendum)."""
    import acquire_sources
    import export_package
    import import_package

    from src.config import server_settings

    repo = tmp_path / "repo"
    inside = repo / "data" / "folder"
    inside.mkdir(parents=True)
    monkeypatch.setattr(server_settings, "REPO_ROOT", repo)
    with pytest.raises(acquire_sources.UsageError, match="inside the repository"):
        acquire_sources._arguments(argparse.Namespace(
            sources_dir=inside, job_id="sources-1", allowed_host=[],
            items=[f"hpo={FIXTURE / FILES['hpo']}"]))
    for extra in (["--transfer-dir", str(inside)],
                  ["--transfer-dir", str(tmp_path), "--sources-dir", str(inside),
                   "--source", f"hpo={'b' * 64}"]):
        args = export_package._parser().parse_args(
            ["--device", "1", "--name", "p", "--contents", "workspace", "--workspace-dir",
             str(tmp_path), "--workspace-name", "w", "--fingerprint", "a" * 64,
             "--job-id", "j", *extra])
        with pytest.raises(export_package.UsageError, match="inside the repository"):
            export_package._request(args)
    argv = ["--package-dir", str(tmp_path / "p"), "--manifest-sha256", "a" * 64, "--name", "w",
            "--job-id", "j", "--workspaces-root", str(inside)]
    with pytest.raises(import_package.UsageError, match="inside the repository"):
        import_package._request(import_package._parser().parse_args(
            [*argv, "--sources-dir", str(inside)]))
    assert import_package._request(import_package._parser().parse_args(argv)
                                   ).workspaces_root == inside.resolve()


# O2: build_knowledge_graph.py --workspace has train_model.py's meaning: a
# bare name is a workspace in the workspaces folder in effect.
def test_a_build_given_a_bare_name_publishes_it_in_the_workspaces_folder_in_effect(
        store, tmp_path):
    """At 949acb0 ``--workspace probe-name`` was a path under the current
    directory: run in the checkout, the build published the workspace in the
    checkout's root (acceptance, O2). A bare name is now a new workspace of
    that name in the workspaces folder in effect, where Build workspace puts
    one; nothing is written under the current directory."""
    import os

    root = Path(os.environ["SHEPHERD_WORKSPACES_ROOT"])
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    sources = [arg for role, digest in store.items() for arg in ("--source", f"{role}={digest}")]
    done = _run(BUILD, cwd, "--workspace", "by-name", *sources, *NUMBERS)
    assert done.returncode == 0, done.output[-3000:]
    assert (root / "by-name" / "split_manifest.json").is_file()
    assert _tree(cwd) == []
    from src.api.services.server_lists import resolve_workspace

    assert resolve_workspace("by-name") == (root / "by-name").resolve()


def test_the_build_workspace_flag_reads_a_name_and_a_path_as_train_model_does(
        saved, tmp_path, monkeypatch):
    """A bare name (no path separator, not absolute) is a workspace in the
    workspaces folder in effect, here the one saved in Settings, held to the
    Datasets form's name rule; a value with a separator, or an absolute one,
    is a path taken as given (``./NAME`` for the current directory). A bare
    name with no workspaces folder in effect is refused: no directory is
    assumed."""
    from build_knowledge_graph import _target

    assert _target("hpo_2026") == saved["workspaces_root"] / "hpo_2026"
    assert _target("./hpo_2026") == Path("hpo_2026")
    assert _target(str(tmp_path / "elsewhere")) == tmp_path / "elsewhere"
    with pytest.raises(SystemExit, match=r"'My WS' is not a workspace name\. A workspace name"):
        _target("My WS")
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    with pytest.raises(SystemExit) as refused:
        _target("hpo_2026")
    said = str(refused.value)
    assert said.startswith("--workspace 'hpo_2026' is a name, so the workspace is built in the "
                           "workspaces folder in effect. No workspaces folder is set"), said
    assert "(./hpo_2026, or an absolute path). Nothing was read or written." in said


# O3: the guides' setup steps run the real build, and the build's refusal
# points at what is true now.
GUIDE_FILES = ("deployment-guide.en.md", "deployment-guide.md")


def _commands(text: str, script: str = r"\w+") -> list:
    """Each ``python scripts/<script>.py`` command in `text` (``python.exe``
    and ``scripts\\`` too): the script's name and its arguments, a command's
    continuation lines (a line ending in a backslash) joined."""
    import re

    lines = text.splitlines()
    found = []
    for i, line in enumerate(lines):
        for match in re.finditer(rf"python(?:\.exe)? scripts[/\\]({script})\.py", line):
            parts, j = [line[match.end():]], i
            while parts[-1].rstrip().endswith("\\") and j + 1 < len(lines):
                j += 1
                parts.append(lines[j])
            found.append((match.group(1), " ".join(p.strip().rstrip("\\") for p in parts)))
    return found


def test_the_guides_setup_steps_build_as_deploy_prints_with_scripts_that_exist():
    """deployment-guide.en.md's "After setup" step 1 read ``python
    scripts/build_knowledge_graph.py`` with no argument, which is refused
    (``--workspace`` is required), the zh guide's next steps the same, and its
    Windows steps ran scripts/download_data.py and scripts/build_kg.py, which do
    not exist (acceptance O3). Every script the guides run exists, no build is
    given without its workspace, and each guide's setup build is the one
    deploy.sh and deploy.cmd print: ``--workspace main``, each source by
    ``--source ROLE=...``, ``--generate-samples`` and both budgets."""
    # deploy.sh echoes each line of the command, ending a continued one in \\${NC}.
    deploy = [arguments for name in ("deploy.sh", "deploy.cmd")
              for _script, arguments in _commands(
                  (REPO / name).read_text(encoding="utf-8").replace("$PY", "python")
                  .replace("\\\\${NC}\"", "\\")
                  .replace(".venv\\Scripts\\python.exe", "python"), "build_knowledge_graph")]
    assert len(deploy) == 2, deploy
    flags = ["--workspace main", "--generate-samples", "--num-train 200000", "--num-val 40000",
             *(f"--source {role}=" for role in FILES)]
    for arguments in deploy:
        assert all(flag in arguments for flag in flags), arguments
    for name in GUIDE_FILES:
        commands = _commands((REPO / name).read_text(encoding="utf-8"))
        missing = sorted({script for script, _ in commands
                          if not (REPO / "scripts" / f"{script}.py").is_file()})
        assert missing == [], (name, missing)
        builds = [arguments for script, arguments in commands
                  if script == "build_knowledge_graph"]
        assert builds and all("--workspace" in arguments for arguments in builds), (name, builds)
        setup = [arguments for arguments in builds if "--workspace main" in arguments]
        assert setup and all(flag in arguments for arguments in setup for flag in flags), \
            (name, setup)


def test_a_missing_annotation_file_is_refused_pointing_at_the_sources_folder_and_the_guide(
        tmp_path):
    """The build's refusal of a missing annotation file pointed at
    data/external/README.md, which only a checkout has (acceptance O3). It now
    says where the file is kept (the source files folder, named by ``--source
    ROLE=SHA256``), the path flag and ``--external-dir``, and the guide section
    that says so, which the guide has."""
    done = _run(BUILD, tmp_path, "--workspace", str(tmp_path / "ws"),
                "--mondo-path", str(FIXTURE / FILES["mondo"]),
                "--hpo-path", str(FIXTURE / FILES["hpo"]),
                "--phenotype-hpoa-path", str(tmp_path / "missing.hpoa"),
                "--genes-to-phenotype-path", str(FIXTURE / FILES["genes_to_phenotype"]),
                *NUMBERS)
    assert done.returncode == 1, done.output[-3000:]
    said = done.output
    assert "Get it in Datasets › Sources, which keeps it in the source files folder, where a " \
           "build names it by --source phenotype_hpoa=<sha256>" in said, said[-2000:]
    assert "--phenotype-hpoa-path or the folder holding it (--external-dir)" in said
    assert 'See the deployment guide §4.12, "One set of data locations for every entry ' \
           'point".' in said
    assert "data/external" not in said and not (tmp_path / "ws").exists()
    assert "### One set of data locations for every entry point" in \
        (REPO / "deployment-guide.en.md").read_text(encoding="utf-8")


# The setup texts' step 1 (round 2 acceptance A6-zh, 2026-12-11): a folder a
# step names by its variable is created by that step, since nothing creates one.
def _setup_text(name: str) -> str:
    """The part of one setup text that names the data folders: the en guide's
    "After setup" step 1, the zh guide's Windows or DGX "下一步" step 1, or the
    next steps deploy.sh and deploy.cmd echo."""
    if name in ("deploy.sh", "deploy.cmd"):
        return "\n".join(line for line in (REPO / name).read_text(encoding="utf-8").splitlines()
                         if line.lstrip().startswith("echo"))
    text = (REPO / GUIDE_FILES[name != "en"]).read_text(encoding="utf-8")
    start, end = {"en": ("**After setup**", "\n2. Get the four"),
                  "zh-windows": ('Write-Host "下一步', 'Write-Host "  2.'),
                  "zh-dgx": ('echo -e "下一步', 'echo -e "  2.')}[name]
    i = text.index(start)
    return text[i:text.index(end, i)]


SETUP_TEXTS = ("en", "zh-windows", "zh-dgx", "deploy.sh", "deploy.cmd")


def _set_and_made(text: str) -> tuple:
    """The folders `text` sets by variable ({variable: folder}) and the
    folders it creates, as written (bash, cmd and PowerShell forms)."""
    import re

    text = re.sub(r"\$\{\w+\}", "", text)
    assigned = {}
    for match in re.finditer(r"export ((?:SHEPHERD_\w+=[^\s`\"]+\s*)+)", text):
        assigned.update(pair.split("=", 1) for pair in match.group(1).split())
    assigned.update(re.findall(r'set "(SHEPHERD_\w+)=([^"]+)"', text))
    assigned.update(re.findall(r'\$env:(SHEPHERD_\w+) = "([^"]+)"', text))
    made = set()
    for match in re.finditer(r"mkdir -p ((?:[^\s&`\"]+\s*)+)", text):
        made.update(match.group(1).split())
    made.update(re.findall(r'mkdir "([^"]+)"', text))
    for match in re.finditer(r"New-Item -ItemType Directory -Force -Path ([^;]+);", text):
        made.update(re.findall(r'"([^"]+)"', match.group(1)))
    return assigned, made


@pytest.mark.parametrize("name", SETUP_TEXTS)
def test_every_setup_text_creates_each_folder_it_sets_by_its_variable(name):
    """At 9bfdc8d the zh guide's two "下一步" blocks set SHEPHERD_WORKSPACES_ROOT
    and SHEPHERD_SOURCES_DIR without creating the folders (the Windows block had
    no command at all), so on a new account steps 2 and 3 were refused: the
    product never creates a data folder. Each setup text now creates every
    folder it sets, and the guides name both folders."""
    assigned, made = _set_and_made(_setup_text(name))
    assert assigned, name
    assert set(assigned.values()) <= made, (name, assigned, made)
    if not name.startswith("deploy"):
        assert set(assigned) == {"SHEPHERD_WORKSPACES_ROOT", "SHEPHERD_SOURCES_DIR"}, name


def _step_one_commands(name: str) -> list:
    """The bash commands of a setup text's step 1, exactly as written."""
    import re

    text = _setup_text(name)
    if name == "en":
        return re.findall(r"`((?:mkdir|export) [^`]+)`", text)
    if name == "zh-dgx":
        return re.findall(r"(mkdir -p .+? && export .+?)\s{2}\(", text)
    return re.findall(r"\$\{YELLOW\}((?:mkdir|export) [^$]+)\$\{NC\}", text)


@pytest.mark.parametrize("name", ("en", "zh-dgx", "deploy.sh"))
def test_a_setup_texts_folder_step_run_as_written_lets_the_next_steps_run(name, tmp_path):
    """Step 1 run as written in bash on a new account (a fresh HOME, nothing
    saved) leaves each folder it sets in place; the source files folder then
    keeps the four fixture files (step 2 by path), and ``--workspace main``
    is a workspace in the workspaces folder (step 3's target). At 9bfdc8d the
    zh DGX step left no folder, and both were refused."""
    commands = _step_one_commands(name)
    assert commands, name
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
    shown = subprocess.run(["bash", "-c", " && ".join(commands) + " && env"], env=env,
                           capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0, shown.stderr
    folders = dict(line.split("=", 1) for line in shown.stdout.splitlines()
                   if line.startswith("SHEPHERD_"))
    assert folders and all(Path(folder).is_dir() for folder in folders.values()), folders
    child = {**os.environ, "HOME": str(home), **folders}
    for variable in LOCATION_VARIABLES:
        if variable not in folders:
            child.pop(variable, None)
    if "SHEPHERD_SOURCES_DIR" in folders:
        done = subprocess.run([sys.executable, str(ACQUIRE),
                               *(f"{role}={FIXTURE / file}" for role, file in FILES.items())],
                              cwd=tmp_path, env=child, capture_output=True, text=True,
                              timeout=600)
        assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
        from src.kg import source_store

        kept = source_store.list_store(Path(folders["SHEPHERD_SOURCES_DIR"]))
        assert sorted(entry.role for entry in kept) == sorted(FILES)
    target = subprocess.run(
        [sys.executable, "-c", "from src.api.services.workspace_builds import "
         "new_workspace_target; print(new_workspace_target('main'))"],
        cwd=REPO, env=child, capture_output=True, text=True, timeout=120)
    assert target.returncode == 0, target.stderr[-2000:]
    assert Path(target.stdout.strip()) == Path(folders["SHEPHERD_WORKSPACES_ROOT"]) / "main"


# =========================================================================== checkpoint B
# Codex's review of 4b0e5b83 (2026-12-15, REVIEW_zh.md): each test below fails there.
#: Text that names no folder: empty, and spaces only.
EMPTY_TEXTS = ("", " ", "\t ")


def test_an_empty_workspace_name_or_path_is_refused_before_any_workspace_is_read(
        tmp_path, monkeypatch, capsys):
    """B2: ``--data-dir ""`` was read as the current folder: argparse made it
    ``Path("")``, which is ``Path(".")``, before the shared rule saw it, so an
    import run inside a workspace previewed that workspace (the same preview
    as ``.``) and a measurement resolved ``.``. Now an empty or blank name or
    path, by flag or as the configuration file's ``data_dir``, is refused by
    the shared rule before anything is read, with the current folder a valid
    workspace. An explicit ``.``, a name and a path with spaces are kept as
    given; a name and a path together are still refused."""
    import import_cohort
    import measure_scorer
    import train_model

    root = tmp_path / "root"
    (root / "ws1").mkdir(parents=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.chdir(root / "ws1")
    importing = ["--kind", "generated", "--label", "gen-val", "--role", "val",
                 "--registry", str(tmp_path)]
    measuring = ["--mode", "disease", "--checkpoint", "c.pt", "--split", "val",
                 "--output", str(tmp_path / "out.json")]
    monkeypatch.setattr(import_cohort, "prepare_version",
                        lambda *a, **k: pytest.fail("an empty workspace was read"))
    for value in EMPTY_TEXTS:
        for flag in ("--data-dir", "--workspace"):
            with pytest.raises(ValueError, match=rf"^An import names its workspace, and {flag} "
                                                 r"is empty.*current folder is not assumed"):
                import_cohort._named_locations(import_cohort.parse_args([*importing, flag, value]))
            assert import_cohort.main([*importing, flag, value]) == 1
            said = capsys.readouterr().err
            assert f"and {flag} is empty" in said and "Nothing was written." in said, said
            with pytest.raises(ValueError,
                               match=rf"^A measurement names its workspace, and {flag} is empty"):
                measure_scorer._named_workspace(measure_scorer.parse_args([*measuring, flag,
                                                                           value]))
            monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", flag, value])
            with pytest.raises(ValueError, match=rf"^A run names its workspace, and {flag} is "
                                                 "empty"):
                train_model.load_config_with_explicit(train_model.parse_args())
        config = tmp_path / "run.yaml"
        config.write_text(json.dumps({"data_dir": value}))
        monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--config",
                                          str(config)])
        with pytest.raises(ValueError, match=r"^A run names its workspace, and data_dir "
                                             r"\(--config\) is empty"):
            train_model.load_config_with_explicit(train_model.parse_args())

    # Kept as given: an explicit ".", a relative path, one with spaces at its ends.
    for given in (".", "ws1", " spaced name "):
        args = import_cohort.parse_args([*importing, "--data-dir", given])
        import_cohort._named_locations(args)
        assert str(args.data_dir) == given
        args = measure_scorer.parse_args([*measuring, "--data-dir", given])
        assert str(measure_scorer._named_workspace(args)) == given
        monkeypatch.setattr(sys, "argv", ["train_model.py", "--stage", "base", "--data-dir",
                                          given])
        assert train_model.load_config_with_explicit(train_model.parse_args())[0].data_dir \
            == given
    assert measure_scorer._named_workspace(measure_scorer.parse_args(
        [*measuring, "--workspace", "ws1"])) == (root / "ws1").resolve()
    with pytest.raises(ValueError, match="name the workspace twice"):
        measure_scorer._named_workspace(measure_scorer.parse_args(
            [*measuring, "--workspace", "ws1", "--data-dir", "."]))


def test_a_build_naming_every_source_leaves_the_ontology_cache_alone(store, tmp_path,
                                                                     monkeypatch):
    """B4: with all four sources named by digest, the build made the ontology
    loader's default cache, an empty ``~/.shepherd/ontologies``, and failed
    (a FileExistsError traceback) where a plain file stood at that path. Now
    it builds with that path missing or a file, and leaves it as it was. (The
    documented fallback that downloads into the cache when MONDO or HPO is
    not named is `test_ontology_selection_cli`'s, its network stood in for.)"""
    sources = [arg for role, digest in store.items() for arg in ("--source", f"{role}={digest}")]
    for case in ("fresh", "occupied"):
        home = tmp_path / case
        (home / ".shepherd").mkdir(parents=True)
        if case == "occupied":
            (home / ".shepherd" / "ontologies").write_text("unused cache placeholder")
        monkeypatch.setenv("HOME", str(home))
        done = _run(BUILD, tmp_path, "--workspace", str(tmp_path / f"ws-{case}"), *sources,
                    *NUMBERS)
        assert done.returncode == 0, done.output[-3000:]
        assert (tmp_path / f"ws-{case}" / "split_manifest.json").is_file()
        if case == "fresh":
            assert _tree(home) == [".shepherd"]
        else:
            assert _tree(home) == [".shepherd", ".shepherd/ontologies"]
            assert (home / ".shepherd" / "ontologies").read_text() == "unused cache placeholder"


def test_the_folders_a_command_uses_are_kept_apart_as_settings_keep_them(tmp_path,
                                                                        monkeypatch):
    """B3: a folder named by its flag was checked alone, so ``--sources-dir``
    or ``--transfer-dir`` naming the workspaces folder in effect, which
    Settings refuses, put source files or a package there (listed as
    workspaces with no fingerprint), and an import's ``--sources-dir`` naming
    the Workspaces in effect added them beside the new workspace. Now the
    folders a command uses, named, in effect or both, are kept apart by
    `KEPT_APART` before anything is written: the same folder, one inside the
    other, a link to it. Separate folders still work, and a job the service
    started compares only the folders it is given, reading no setting."""
    import acquire_sources
    import export_package
    import import_package

    from src.config import server_settings

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, sources, registry, transfer, other, package = (
        tmp_path / name for name in ("Workspaces", "sources", "registry", "transfer", "other",
                                     "package"))
    for folder in (root / "ws1", root / "inner", sources / "inner", registry, transfer,
                   other, package):
        folder.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    before = _tree(tmp_path)

    def acquire(folder, **runner):
        return acquire_sources._arguments(argparse.Namespace(
            sources_dir=folder, job_id="sources-1", allowed_host=[],
            items=[f"hpo={FIXTURE / FILES['hpo']}"], **runner))

    def export(*extra):
        return export_package._request(export_package._parser().parse_args(
            ["--device", "1", "--name", "p", "--contents", "workspace", "--workspace-name",
             "ws1", "--fingerprint", "a" * 64, "--job-id", "package_export-1", *extra]))

    def import_(*extra):
        return import_package._request(import_package._parser().parse_args(
            ["--package-dir", str(package), "--manifest-sha256", "a" * 64, "--name", "second",
             "--job-id", "package_import-1", *extra]))

    over = r"(is|lies inside|contains)"
    for folder in (root, root / "inner", link, tmp_path):
        with pytest.raises(acquire_sources.UsageError, match=(
                rf"^the source files folder .+ \(--sources-dir\) {over} the workspaces folder "
                rf".+ \(in effect\)\. The source files folder is kept apart")):
            acquire(folder)
        with pytest.raises(export_package.UsageError, match=(
                rf"^the transfer folder .+ \(--transfer-dir\) {over} the workspaces folder "
                rf".+ \(in effect\)\. The transfer folder is kept apart")):
            export("--transfer-dir", str(folder))
        with pytest.raises(import_package.UsageError, match=(
                rf"^the source files folder .+ \(--sources-dir\) {over} the workspaces folder "
                rf".+ \(in effect\)\. The source files folder is kept apart")):
            import_("--sources-dir", str(folder))
    # Mixed and named: the transfer folder in effect and a source files folder
    # named, a registry named inside a source files folder named, the two
    # folders of an import named by flag.
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    with pytest.raises(export_package.UsageError, match=(
            r"^the transfer folder .+ \(in effect\) is the source files folder .+ "
            r"\(--sources-dir\)")):
        export("--sources-dir", str(transfer), "--source", f"hpo={'b' * 64}")
    with pytest.raises(import_package.UsageError, match=(
            r"^the source files folder .+ \(--sources-dir\) contains the results registry .+ "
            r"\(--registry\)")):
        import_("--sources-dir", str(sources), "--registry", str(sources / "inner"))
    with pytest.raises(import_package.UsageError, match=(
            r"^the source files folder .+ \(--sources-dir\) is the workspaces folder .+ "
            r"\(--workspaces-root\)")):
        import_("--workspaces-root", str(other), "--sources-dir", str(other))
    assert _tree(tmp_path) == before

    # Folders kept apart still work, named or in effect.
    assert acquire(sources)[0] == sources.resolve()
    request = export("--sources-dir", str(sources), "--source", f"hpo={'b' * 64}", "--results",
                     "--registry", str(registry))
    assert (request.transfer_dir, request.workspace_dir, request.sources_dir) == (
        transfer.resolve(), (root / "ws1").resolve(), sources.resolve())
    request = import_("--sources-dir", str(sources), "--registry", str(registry))
    assert (request.workspaces_root, request.sources_dir, request.registry) == (
        root.resolve(), sources.resolve(), registry.resolve())
    assert _tree(tmp_path) == before

    # A job the runner started (its record and its parent prove it, D3) reads no
    # setting: the service kept its folders apart when it started it. The folders
    # it is given are still kept apart from each other. A --progress-file given by
    # hand proves nothing (BACKLOG 107; test_write_rule.py).
    progress = ["--progress-file", _runner_child(monkeypatch)]
    read = []
    for key, reader in list(server_settings._READERS.items()):
        monkeypatch.setitem(server_settings._READERS, key,
                            lambda environ=None, key=key, reader=reader:
                            read.append(key) or reader(environ))
    assert acquire(sources, progress_file=Path(progress[1]))[0] == sources.resolve()
    assert export("--transfer-dir", str(transfer), "--workspace-dir", str(root / "ws1"),
                  *progress).transfer_dir == transfer.resolve()
    assert import_("--workspaces-root", str(root), "--sources-dir", str(sources),
                   *progress).sources_dir == sources.resolve()
    assert read == []
    with pytest.raises(import_package.UsageError, match=r"\(--sources-dir\) is the workspaces"):
        import_("--workspaces-root", str(root), "--sources-dir", str(root), *progress)
    with pytest.raises(export_package.UsageError, match=r"\(--transfer-dir\) is the source"):
        export("--transfer-dir", str(transfer), "--workspace-dir", str(root / "ws1"),
               "--sources-dir", str(transfer), "--source", f"hpo={'b' * 64}", *progress)
    assert read == []


def test_acquire_sources_into_the_workspaces_folder_is_refused_and_writes_nothing(tmp_path,
                                                                                 monkeypatch):
    """B3, as Codex ran it: ``acquire_sources.py --sources-dir`` naming the
    workspaces folder in effect kept the file there (an ``hpo`` entry the
    workspaces list showed with no fingerprint). Now it is refused (exit 2)
    and nothing is written: no folder, no staging, no receipt."""
    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root = tmp_path / "Workspaces"
    (root / "demo").mkdir(parents=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    before = _tree(tmp_path)
    done = _run(ACQUIRE, tmp_path, "--sources-dir", str(root), f"hpo={FIXTURE / FILES['hpo']}")
    assert done.returncode == 2, done.output[-3000:]
    assert "(--sources-dir) is the workspaces folder" in done.output
    assert done.output.rstrip().endswith("Nothing was done."), done.output[-500:]
    assert _tree(tmp_path) == before


def _acquire_request(folder, **runner):
    """`acquire_sources.py`'s arguments for an HPO file kept into `folder`."""
    import acquire_sources

    return acquire_sources._arguments(argparse.Namespace(
        sources_dir=folder, job_id="sources-1", allowed_host=[],
        items=[f"hpo={FIXTURE / FILES['hpo']}"], **runner))


def _export_request(*extra):
    """`export_package.py`'s request for a workspace package, as by hand."""
    import export_package

    return export_package._request(export_package._parser().parse_args(
        ["--device", "1", "--name", "p", "--contents", "workspace", "--workspace-name",
         "ws1", "--fingerprint", "a" * 64, "--job-id", "package_export-1", *extra]))


def _import_request(package: Path, *extra):
    """`import_package.py`'s request for the package in `package`, as by hand."""
    import import_package

    return import_package._request(import_package._parser().parse_args(
        ["--package-dir", str(package), "--manifest-sha256", "a" * 64, "--name", "second",
         "--job-id", "package_import-1", *extra]))


def _runner_child(monkeypatch) -> str:
    """**This process as a data job's child the runner started** (the owner's
    decision D3, 2026-12-16; `job_progress.started_by_runner`): the runner's pid,
    this process's parent, in OWNER_ENV, and its open record, owned by that pid,
    beside the progress file returned, as the runner writes it before the child
    starts. A ``--progress-file`` alone proves nothing (BACKLOG 107)."""
    from src.utils import job_progress

    records = job_progress.job_records_directory()
    job_id = "sources-20261216-000000-abcdef"
    records.mkdir(parents=True, exist_ok=True)
    job_progress.record_path(records, job_id).write_text(json.dumps({
        "format": job_progress.RECORD_FORMAT, "job_id": job_id, "kind": "sources",
        "resource": "data", "status": "starting", "owner_pid": os.getppid(),
        "owner_identity": None, "pid": None, "started": "2026-12-16T00:00:00Z", "ended": None,
        "exit_code": None, "error_message": None, "inputs": {}, "owned_paths": []}))
    monkeypatch.setenv(job_progress.OWNER_ENV, str(os.getppid()))
    return str(job_progress.progress_file(records, job_id))


def _apart_words(newer: str, newer_at: Path, newer_from: str, relation: str, older: str,
                 older_at: Path, older_from: str) -> str:
    """A command's refusal of two folders that overlap, as a pattern: the newer
    of the two first (`server_settings._apart_refusal`), each path with where it
    came from."""
    import re

    return (rf"^the {newer} {re.escape(str(newer_at))} \({re.escape(newer_from)}\) "
            rf"{relation} the {older} {re.escape(str(older_at))} \({re.escape(older_from)}\)\. ")


def test_a_commands_folder_is_kept_apart_from_a_newer_one_in_effect_too(tmp_path,
                                                                        monkeypatch):
    """Codex's recheck of 116ce00c (B3, P2): only a pair whose newer folder was
    the command's own was checked, so three mixes Settings refuses went on:
    ``import_package.py --workspaces-root S`` (S the source files folder in
    effect, ``--sources-dir`` left out) published the workspace in S;
    ``acquire_sources.py --sources-dir T`` (T the transfer folder in effect)
    kept the file in T; and ``export_package.py --workspace-dir D
    --transfer-dir D``, with the workspaces folder in effect elsewhere, wrote
    the package inside the workspace it carries. Now each pair is checked
    whichever of the two the command uses, and the export's workspace is kept
    apart from its transfer folder: the same folder, either inside the other,
    a link to it, refused before anything is written, the words naming both
    folders and where each came from. Separate folders, an old workspace
    named by its path and the folder beside it still work, and a folder in
    effect read for the check adds nothing the command was not asked to."""
    import acquire_sources
    import export_package
    import import_package

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, sources, transfer = (tmp_path / "Workspaces", tmp_path / "s-parent" / "sources",
                               tmp_path / "t-parent" / "transfer")
    legacy, other, sources2, package = (tmp_path / name for name in
                                        ("legacy", "other", "sources2", "package"))
    demo = legacy / "demo"
    for folder in (root / "ws1", sources / "inner", transfer / "inner", demo / "inner",
                   legacy / "stick", other, sources2, package):
        folder.mkdir(parents=True)
    for name, target in (("link-s", sources), ("link-t", transfer), ("link-demo", demo)):
        (tmp_path / name).symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    s, t = sources.resolve(), transfer.resolve()
    before = _tree(tmp_path)

    # (a) The workspaces folder named is the source files folder in effect,
    # inside it, holds it, or a link to it.
    for named, relation in ((sources, "is"), (sources / "inner", "contains"),
                            (sources.parent, "lies inside"), (tmp_path / "link-s", "is")):
        with pytest.raises(import_package.UsageError, match=_apart_words(
                "source files folder", s, "in effect", relation, "workspaces folder",
                named.resolve(), "--workspaces-root")
                + "The source files folder is kept apart"):
            _import_request(package, "--workspaces-root", str(named))
    # (b) The source files folder named is the transfer folder in effect, the
    # same ways round; an import's --sources-dir so too.
    for named, relation in ((transfer, "is"), (transfer / "inner", "contains"),
                            (transfer.parent, "lies inside"), (tmp_path / "link-t", "is")):
        with pytest.raises(acquire_sources.UsageError, match=_apart_words(
                "transfer folder", t, "in effect", relation, "source files folder",
                named.resolve(), "--sources-dir") + "The transfer folder is kept apart"):
            _acquire_request(named)
    with pytest.raises(import_package.UsageError, match=_apart_words(
            "transfer folder", t, "in effect", "is", "source files folder", t,
            "--sources-dir")):
        _import_request(package, "--workspaces-root", str(other), "--sources-dir",
                        str(transfer))
    # (c) The transfer folder named is the workspace exported (named by its
    # path, the workspaces folder in effect elsewhere), inside it, holds it, or
    # a link to it; and the workspace named by a link.
    for workspace, named, relation in ((demo, demo, "is"), (demo, demo / "inner", "lies inside"),
                                       (demo, legacy, "contains"),
                                       (demo, tmp_path / "link-demo", "is"),
                                       (tmp_path / "link-demo", demo, "is")):
        with pytest.raises(export_package.UsageError, match=_apart_words(
                "transfer folder", named.resolve(), "--transfer-dir", relation, "workspace",
                demo.resolve(), "--workspace-dir") + "The transfer folder is kept apart"):
            _export_request("--workspace-dir", str(workspace), "--transfer-dir", str(named))
    assert _tree(tmp_path) == before

    # Separate folders still work, named or in effect, and a folder in effect
    # read only for the check adds nothing: no source files, no test results.
    request = _import_request(package, "--workspaces-root", str(other))
    assert (request.workspaces_root, request.sources_dir, request.registry) == (
        other.resolve(), None, None)
    request = _import_request(package, "--sources-dir", str(sources))
    assert (request.workspaces_root, request.sources_dir) == (root.resolve(), s)
    assert _acquire_request(sources2)[0] == sources2.resolve()
    assert _acquire_request(None)[0] == s
    # An old workspace named by its path exports into the transfer folder in
    # effect, or into the folder beside it: a workspace named by its path makes
    # no workspaces folder of its parent.
    for extra, into in (([], t), (["--transfer-dir", str(legacy / "stick")],
                                  (legacy / "stick").resolve())):
        request = _export_request("--workspace-dir", str(demo), *extra)
        assert (request.transfer_dir, request.workspace_dir) == (into, demo)
    request = _export_request()
    assert (request.transfer_dir, request.workspace_dir) == (t, (root / "ws1").resolve())
    assert _tree(tmp_path) == before


def test_a_job_the_service_started_keeps_its_folders_when_the_settings_change(tmp_path,
                                                                             monkeypatch):
    """A job the runner started (its record and its parent prove it: D3,
    2026-12-16) keeps the folders the service resolved and kept apart when it
    started it, and reads no setting, the reverse pairs of Codex's recheck of
    116ce00c included: settings changed since, which refuse the same command run
    by hand, do not change its choice. By hand, with ``--progress-file`` or not,
    the same commands are refused (BACKLOG 107)."""
    import acquire_sources
    import export_package
    import import_package

    from src.config import server_settings

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, sources, transfer, package = (tmp_path / name for name in
                                        ("Workspaces", "sources", "transfer", "package"))
    for folder in (root / "ws1", sources, transfer, package):
        folder.mkdir(parents=True)
    # Since the service started the jobs, the source files folder was set to
    # its workspaces folder, the transfer folder to its source files folder,
    # and the workspaces folder to its transfer folder.
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(root))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(sources))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(transfer))
    before = _tree(tmp_path)
    by_hand = (
        (import_package.UsageError, lambda *more: _import_request(
            package, "--workspaces-root", str(root), *more)),
        (acquire_sources.UsageError, lambda *more: _acquire_request(
            sources, **({"progress_file": Path(more[1])} if more else {}))),
        (export_package.UsageError, lambda *more: _export_request(
            "--workspace-dir", str(root / "ws1"), "--transfer-dir", str(transfer), *more)),
    )
    for refused, run in by_hand:
        with pytest.raises(refused, match=r"kept apart"):
            run()
        with pytest.raises(refused, match=r"kept apart"):
            run("--progress-file", str(tmp_path / "job.progress.json"))
    progress = ("--progress-file", _runner_child(monkeypatch))
    read = []
    for key, reader in list(server_settings._READERS.items()):
        monkeypatch.setitem(server_settings._READERS, key,
                            lambda environ=None, key=key, reader=reader:
                            read.append(key) or reader(environ))
    imported, acquired, exported = (run(*progress) for _refused, run in by_hand)
    assert (imported.workspaces_root, imported.sources_dir, imported.registry) == (
        root.resolve(), None, None)
    assert acquired[0] == sources.resolve()
    assert (exported.transfer_dir, exported.workspace_dir) == (transfer.resolve(), root / "ws1")
    assert read == []
    assert _tree(tmp_path) == before


def test_the_reverse_mixes_exit_2_writing_nothing_and_a_round_trip_still_works(
        tmp_path, monkeypatch):
    """Codex's recheck of 116ce00c as he ran it, by the commands themselves:
    with the workspaces, source files and transfer folders set apart, an
    acquisition, an export and an import into separate folders work (the
    imported workspace's split_manifest.json is the exported one's, byte for
    byte), and the three reverse mixes exit 2 before anything is written: no
    workspace, source file, staging, receipt or package, the tree unchanged."""
    _no_location_variables(monkeypatch)
    root, sources, transfer, other, home = (tmp_path / name for name in
                                            ("Workspaces", "sources", "transfer", "other",
                                             "home"))
    for folder in (root, sources, transfer, other, home):
        folder.mkdir()
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(home / "settings.json"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    export, import_ = REPO / "scripts" / "export_package.py", REPO / "scripts" / "import_package.py"
    done = _run(BUILD, tmp_path, "--workspace", "demo", "--mondo-path",
                str(FIXTURE / FILES["mondo"]), "--hpo-path", str(FIXTURE / FILES["hpo"]),
                "--phenotype-hpoa-path", str(FIXTURE / FILES["phenotype_hpoa"]),
                "--genes-to-phenotype-path", str(FIXTURE / FILES["genes_to_phenotype"]),
                *NUMBERS)
    assert done.returncode == 0, done.output[-3000:]
    demo = root / "demo"
    hpo = f"hpo={FIXTURE / FILES['hpo']}"

    def digest(path: Path) -> str:
        import hashlib

        return hashlib.sha256(path.read_bytes()).hexdigest()

    done = _run(ACQUIRE, tmp_path, hpo)
    assert done.returncode == 0, done.output[-3000:]
    package_args = ["--device", str(transfer.stat().st_dev), "--contents", "workspace",
                    "--workspace-name", "demo", "--fingerprint",
                    digest(demo / "split_manifest.json"), "--source",
                    f"hpo={digest(FIXTURE / FILES['hpo'])}"]
    done = _run(export, tmp_path, "--name", "copy-test", *package_args)
    assert done.returncode == 0, done.output[-3000:]
    record = transfer / "copy-test" / "shepherd-package.json"
    importing = ["--package-dir", str(record.parent), "--manifest-sha256", digest(record)]
    done = _run(import_, tmp_path, *importing, "--name", "second", "--workspaces-root",
                str(other), "--sources-dir", str(sources))
    assert done.returncode == 0, done.output[-3000:]
    assert digest(other / "second" / "split_manifest.json") == \
        digest(demo / "split_manifest.json")

    before = _tree(tmp_path)
    s, t = sources.resolve(), transfer.resolve()
    for script, args, words in (
            (import_, [*importing, "--name", "third", "--workspaces-root", str(sources)],
             f"the source files folder {s} (in effect) is the workspaces folder {s} "
             "(--workspaces-root)"),
            (ACQUIRE, ["--sources-dir", str(transfer), hpo],
             f"the transfer folder {t} (in effect) is the source files folder {t} "
             "(--sources-dir)"),
            (export, ["--name", "copy-c", *package_args, "--workspace-dir", str(demo),
                      "--transfer-dir", str(demo)],
             f"the transfer folder {demo.resolve()} (--transfer-dir) is the workspace "
             f"{demo.resolve()} (--workspace-dir)")):
        if script == export:
            monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(other))
        done = _run(script, tmp_path, *args)
        assert done.returncode == 2, done.output[-3000:]
        assert words in done.stderr, done.stderr[-1500:]
        assert done.stderr.rstrip().endswith("Nothing was done."), done.stderr[-500:]
        assert _tree(tmp_path) == before, script.name


def _settings_file(path: Path, applied: dict) -> None:
    """A settings file holding `applied` (key -> folder) saved and applied, as
    an older or hand-edited file can hold it: Settings' own save refuses two
    folders at one path, so this one is written as it is."""
    values = {key: str(folder) for key, folder in applied.items()}
    path.write_text(json.dumps({"format": "shepherd-deployment-settings/1", "applied": values,
                                "saved": values, "applied_at": "2026-12-15T00:00:00Z",
                                "saved_at": "2026-12-15T00:00:00Z"}))


def test_a_folder_named_by_its_flag_is_kept_apart_from_the_other_folder_in_effect_too(
        tmp_path, monkeypatch):
    """Codex's recheck of 116ce00c, round 2 (F1, P2): a folder named by its
    flag was compared with the other side's own folder when the command named
    that one too, never with the other side's folder in effect, so naming the
    other side elsewhere let the files land in a folder Settings keeps apart:
    ``import_package.py --workspaces-root S --sources-dir O2`` (S the source
    files folder in effect) published the workspace among the source files;
    ``--sources-dir`` naming the workspaces folder or the registry in effect,
    with ``--workspaces-root`` or ``--registry`` elsewhere, kept source files
    there; ``export_package.py --transfer-dir S --sources-dir O2`` wrote the
    package among the source files. Now each folder the command names is
    compared with the other side's own folder and with the one in effect,
    refused before anything is written, the words naming where each came
    from; folders apart from both still work."""
    import export_package
    import import_package

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, registry, sources, transfer, other, other2, package = (
        tmp_path / name for name in ("Workspaces", "registry", "sources", "transfer", "other",
                                     "other2", "package"))
    for folder in (root / "ws1", registry, sources, transfer, other, other2, package):
        folder.mkdir(parents=True)
    for variable, folder in (("SHEPHERD_WORKSPACES_ROOT", root), ("SHEPHERD_REGISTRY", registry),
                             ("SHEPHERD_SOURCES_DIR", sources),
                             ("SHEPHERD_TRANSFER_DIR", transfer)):
        monkeypatch.setenv(variable, str(folder))
    w, r, s = root.resolve(), registry.resolve(), sources.resolve()
    source = ["--source", f"hpo={'b' * 64}"]
    before = _tree(tmp_path)
    for refused, extra, words in (
            (import_package.UsageError,
             ["--workspaces-root", str(sources), "--sources-dir", str(other2)],
             _apart_words("source files folder", s, "in effect", "is", "workspaces folder", s,
                          "--workspaces-root")),
            (import_package.UsageError,
             ["--workspaces-root", str(other), "--sources-dir", str(root)],
             _apart_words("source files folder", w, "--sources-dir", "is", "workspaces folder",
                          w, "in effect")),
            (import_package.UsageError,
             ["--workspaces-root", str(other2), "--sources-dir", str(registry), "--registry",
              str(other)],
             _apart_words("source files folder", r, "--sources-dir", "is", "results registry",
                          r, "in effect")),
            (import_package.UsageError,
             ["--workspaces-root", str(other), "--sources-dir", str(other2), "--registry",
              str(sources)],
             _apart_words("source files folder", s, "in effect", "is", "results registry", s,
                          "--registry")),
            (export_package.UsageError,
             ["--transfer-dir", str(sources), "--sources-dir", str(other2), *source],
             _apart_words("transfer folder", s, "--transfer-dir", "is", "source files folder",
                          s, "in effect")),
            (export_package.UsageError,
             ["--transfer-dir", str(registry), "--results", "--registry", str(other)],
             _apart_words("transfer folder", r, "--transfer-dir", "is", "results registry", r,
                          "in effect"))):
        with pytest.raises(refused, match=words + "The (source files|transfer) folder is kept"):
            if refused is import_package.UsageError:
                _import_request(package, *extra)
            else:
                _export_request(*extra)
    assert _tree(tmp_path) == before

    # Folders apart from the other side's own and the one in effect still work.
    request = _import_request(package, "--workspaces-root", str(other), "--sources-dir",
                              str(other2))
    assert (request.workspaces_root, request.sources_dir, request.registry) == (
        other.resolve(), other2.resolve(), None)
    request = _export_request("--transfer-dir", str(other), "--sources-dir", str(other2),
                              *source)
    assert (request.transfer_dir, request.sources_dir) == (other.resolve(), other2.resolve())
    assert _tree(tmp_path) == before


def test_a_folder_set_that_its_own_reader_refuses_is_still_kept_apart(tmp_path, monkeypatch):
    """Codex's recheck of 116ce00c, round 2 (F3, P2): of two folders set at
    one path the newer one's reader refuses itself (`_apart_in_effect`), and
    the command's check read that refusal as no folder at all, so the pair
    was skipped: ``SHEPHERD_SOURCES_DIR=T`` set for ``acquire_sources.py``
    (T the transfer folder applied) kept the file beside the packages;
    ``SHEPHERD_WORKSPACES_ROOT=S`` or ``=T`` let ``import_package.py``, named
    by ``--workspaces-root S`` or not, and ``build_knowledge_graph.py
    --workspace NAME`` write a workspace among the source files or on the
    transfer drive; and two folders applied at one path, which Settings
    refuses, did the same with no variable. Now the folder set is compared
    even when its own reader refuses it, said "set, not in effect", refused
    before anything is read or written (acquire exits 2, the build 1 as its
    other refusals do, BACKLOG 108); folders set apart still work."""
    import acquire_sources
    import import_cohort
    import import_package
    from build_knowledge_graph import _target

    from src.config import server_settings

    _no_location_variables(monkeypatch)
    data, home = tmp_path / "data", tmp_path / "home"
    root, registry, sources, transfer, package = (
        data / name for name in ("Workspaces", "registry", "sources", "transfer", "package"))
    for folder in (root, registry, sources, transfer, package, home):
        folder.mkdir(parents=True)
    settings = home / "settings.json"
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(settings))
    monkeypatch.setenv("HOME", str(home))
    apart = {"workspaces_root": root, "registry": registry, "sources_dir": sources,
             "transfer_dir": transfer}
    _settings_file(settings, apart)
    w, s, t = root.resolve(), sources.resolve(), transfer.resolve()
    set_ = "set, not in effect"
    before = _tree(data)

    # The source files folder set for the command to the transfer folder applied.
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(transfer))
    assert server_settings.transfer_directory().value is None
    transfer_words = _apart_words("transfer folder", t, set_, "is", "source files folder", t,
                                  "in effect") + "The transfer folder is kept apart"
    with pytest.raises(acquire_sources.UsageError, match=transfer_words):
        _acquire_request(None)
    hpo = f"hpo={FIXTURE / FILES['hpo']}"
    done = _run(ACQUIRE, tmp_path, hpo)
    assert done.returncode == 2, done.output[-3000:]
    assert f"the transfer folder {t} (set, not in effect) is the source files folder {t} " \
           "(in effect)" in done.stderr, done.stderr[-1500:]
    assert done.stderr.rstrip().endswith("Nothing was done."), done.stderr[-500:]
    monkeypatch.delenv("SHEPHERD_SOURCES_DIR")

    # The workspaces folder set for the command to the source files folder
    # applied, then to the transfer folder applied: an import, named by
    # --workspaces-root or not, and a build by name.
    for folder, newer, at in ((sources, "source files folder", s),
                              (transfer, "transfer folder", t)):
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(folder))
        for extra, origin in (([], "in effect"), (["--workspaces-root", str(folder)],
                                                  "--workspaces-root")):
            with pytest.raises(import_package.UsageError, match=_apart_words(
                    newer, at, set_, "is", "workspaces folder", at, origin)):
                _import_request(package, *extra)
        # A name is a place in the workspaces folder in effect; where a workspace
        # may be written is the build's one publish's decision, for a name and a
        # path alike (the write rule, 2026-12-16; `write_and_publish`).
        target = _target("newws")
        assert target == at / "newws"
        with pytest.raises(server_settings.KeptApart) as raised:
            server_settings.write_apart("workspaces_root", target, what="The workspace")
        assert str(raised.value).startswith(
            f"The workspace {at / 'newws'} would be written in the workspaces folder {at} (in "
            f"effect), which is the {newer} {at} ({set_}). ")
    words = (f"The workspace {t / 'newws'} would be written in the workspaces folder {t} (in "
             f"effect), which is the transfer folder {t} (set, not in effect). ")
    for named in ("newws", str(t / "newws")):
        done = _run(BUILD, tmp_path, "--workspace", named, "--mondo-path",
                    str(FIXTURE / FILES["mondo"]), "--hpo-path", str(FIXTURE / FILES["hpo"]),
                    "--phenotype-hpoa-path", str(FIXTURE / FILES["phenotype_hpoa"]),
                    "--genes-to-phenotype-path", str(FIXTURE / FILES["genes_to_phenotype"]),
                    *NUMBERS)
        assert done.returncode == 1, done.output[-3000:]
        assert words in done.stderr, done.stderr[-1500:]
        assert "A path builds where it names instead" not in done.stderr
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")

    # The registry set for the command to the source files folder applied:
    # import_cohort.py's registry in effect.
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(sources))
    with pytest.raises(ValueError, match=_apart_words(
            "source files folder", s, set_, "is", "results registry", s, "in effect")):
        import_cohort._named_locations(import_cohort.parse_args(
            ["--kind", "generated", "--label", "gen-val", "--role", "val", "--data-dir",
             str(tmp_path / "ws")]))
    monkeypatch.delenv("SHEPHERD_REGISTRY")

    # Two folders applied at one path, no variable: a file Settings refuses.
    _settings_file(settings, {**apart, "workspaces_root": sources})
    with pytest.raises(import_package.UsageError, match=_apart_words(
            "source files folder", s, set_, "is", "workspaces folder", s, "in effect")):
        _import_request(package)
    _settings_file(settings, {**apart, "sources_dir": transfer})
    with pytest.raises(acquire_sources.UsageError, match=transfer_words):
        _acquire_request(None)
    assert _tree(data) == before

    # Folders set apart still work.
    _settings_file(settings, apart)
    assert _acquire_request(None)[0] == s
    assert _import_request(package).workspaces_root == w
    assert _target("newws") == w / "newws"
    assert _tree(data) == before


def test_import_cohort_keeps_its_registry_apart_from_the_source_files_and_transfer_folders(
        tmp_path, monkeypatch, capsys):
    """Codex's recheck of 116ce00c, round 2 (F2, P2): ``import_cohort.py
    --registry`` was held only to the registry's own rule, never kept apart
    (`KEPT_APART`) from the source files and transfer folders in effect, so a
    committed data version landed among the source files or on the transfer
    drive beside its packages, where ``import_package.py --registry`` is
    refused for exactly this. Now the same folder, either inside the other
    or a link to it is refused before anything is read or written, with the
    command's own refusal (exit 1, as its other folder refusals, BACKLOG
    108); a registry apart from both is taken, named or in effect."""
    import import_cohort

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    registry, sources, transfer = (tmp_path / "registry", tmp_path / "s-parent" / "sources",
                                   tmp_path / "t-parent" / "transfer")
    for folder in (registry, sources / "inner", transfer / "inner"):
        folder.mkdir(parents=True)
    for name, target in (("link-s", sources), ("link-t", transfer)):
        (tmp_path / name).symlink_to(target, target_is_directory=True)
    for variable, folder in (("SHEPHERD_REGISTRY", registry), ("SHEPHERD_SOURCES_DIR", sources),
                             ("SHEPHERD_TRANSFER_DIR", transfer)):
        monkeypatch.setenv(variable, str(folder))
    s, t = sources.resolve(), transfer.resolve()
    argv = ["--kind", "generated", "--label", "gen-val", "--role", "val", "--data-dir",
            str(tmp_path / "ws")]
    before = _tree(tmp_path)
    for named, newer, at, relation in (
            (sources, "source files folder", s, "is"),
            (sources / "inner", "source files folder", s, "contains"),
            (sources.parent, "source files folder", s, "lies inside"),
            (tmp_path / "link-s", "source files folder", s, "is"),
            (transfer, "transfer folder", t, "is"),
            (transfer / "inner", "transfer folder", t, "contains"),
            (tmp_path / "link-t", "transfer folder", t, "is")):
        assert import_cohort.main([*argv, "--registry", str(named)]) == 1
        said = capsys.readouterr().err
        assert said.startswith(f"import_cohort: refused: the {newer} {at} (in effect) {relation} "
                               f"the results registry {named.resolve()} (--registry). The "
                               f"{newer} is kept apart"), said
        assert said.rstrip().endswith("Nothing was written."), said
    assert _tree(tmp_path) == before
    for given, taken in ((["--registry", str(registry)], registry), ([], registry.resolve())):
        args = import_cohort.parse_args([*argv, *given])
        import_cohort._named_locations(args)
        assert args.registry == taken
    assert _tree(tmp_path) == before


class _SecondPath:
    """`server_settings`' `os` with each alias a second path to its target, as
    a bind mount or a volume mounted twice is: a stat of the alias, or of a
    path below it, is the target's; everything else is `os`'s own. With
    `inodes` False every stat says inode 0, as some Windows volumes do."""

    def __init__(self, aliases: dict, inodes: bool = True) -> None:
        self.aliases, self.inodes = aliases, inodes

    def __getattr__(self, name: str):
        return getattr(os, name)

    def stat(self, path, *args, **kwargs):
        path = Path(path)
        for alias, target in self.aliases.items():
            if path == alias or alias in path.parents:
                path = target / path.relative_to(alias)
        found = os.stat(path, *args, **kwargs)
        if self.inodes:
            return found
        return os.stat_result((found.st_mode, 0, *tuple(found)[2:10]))


def test_the_same_folder_reached_by_another_path_is_kept_apart_too(tmp_path, monkeypatch):
    """Codex's recheck of 116ce00c, round 2 (F4, P3): folders were compared
    by resolved path only, so a second path to the same folder that is not a
    link (a bind mount, a volume mounted twice) was taken for another folder:
    ``acquire_sources.py --sources-dir`` at a second path to the transfer
    folder kept the file among the packages, ``export_package.py
    --transfer-dir`` at one to the workspaces folder wrote the package there,
    and Settings' own check had the same limit. Now the folders and their
    parents are compared by device and inode as well, by the command and by
    Settings, the words saying "by another path"; an inode of 0 compares
    nothing, so distinct folders are never refused for it."""
    import re

    import acquire_sources
    import export_package

    from src.config import server_settings
    from src.config.deployment_settings import KEY_SOURCES_DIR, KEY_WORKSPACES_ROOT

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, transfer, mounts, other = (tmp_path / name for name in
                                     ("Workspaces", "transfer", "mounts", "other"))
    t_alias, w_alias = mounts / "T_alias", mounts / "W_alias"
    for folder in (root / "ws1", transfer / "inner", t_alias / "inner", w_alias, other):
        folder.mkdir(parents=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    w, t = root.resolve(), transfer.resolve()
    t_alias, w_alias = t_alias.resolve(), w_alias.resolve()
    monkeypatch.setattr(server_settings, "os", _SecondPath({t_alias: t, w_alias: w}))
    before = _tree(tmp_path)

    for named, relation in ((t_alias, "is"), (t_alias / "inner", "contains")):
        with pytest.raises(acquire_sources.UsageError, match=_apart_words(
                "transfer folder", t, "in effect", f"{relation}, by another path,",
                "source files folder", named, "--sources-dir")
                + "The transfer folder is kept apart"):
            _acquire_request(named)
    with pytest.raises(export_package.UsageError, match=_apart_words(
            "transfer folder", w_alias, "--transfer-dir", "is, by another path,",
            "workspaces folder", w, "in effect")):
        _export_request("--transfer-dir", str(w_alias))
    with pytest.raises(server_settings.DirectoryRefused, match=(
            rf"^the source files folder {re.escape(str(w_alias))} is, by another path, the "
            rf"workspaces folder {re.escape(str(w))}\. The source files folder is kept apart")):
        server_settings.check_data_location(KEY_SOURCES_DIR, str(w_alias),
                                            beside={KEY_WORKSPACES_ROOT: (str(root),)})
    assert _tree(tmp_path) == before
    # Separate folders still work; with every inode 0 nothing compares equal.
    assert _acquire_request(other)[0] == other.resolve()
    monkeypatch.setattr(server_settings, "os", _SecondPath({}, inodes=False))
    assert server_settings._overlap(other.resolve(), t) is None
    assert _acquire_request(other)[0] == other.resolve()
    assert _export_request("--transfer-dir", str(other)).transfer_dir == other.resolve()
    assert _tree(tmp_path) == before


def test_an_import_given_a_registry_holds_it_to_the_registry_rule(tmp_path, monkeypatch):
    """B6 (O-R2-2): ``import_package.py --registry`` was checked only for
    being absolute, so a folder inside the repository, or one that is not
    there, was taken and the import went on to skip its results. Now it is
    held to the registry's own rule, as the one in Settings is, and refused
    before the import starts; left out, no registry is opened, whatever is
    in effect."""
    import re

    import import_package

    _no_location_variables(monkeypatch)
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(tmp_path / "none.json"))
    root, registry, package = tmp_path / "root", tmp_path / "registry", tmp_path / "package"
    for folder in (root, registry, package):
        folder.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))

    def import_(*extra):
        return import_package._request(import_package._parser().parse_args(
            ["--package-dir", str(package), "--manifest-sha256", "a" * 64, "--name", "w",
             "--workspaces-root", str(root), "--job-id", "package_import-1", *extra]))

    for given, words in ((REPO / "tests", "inside the repository"),
                         (tmp_path / "absent", "does not exist or is not a directory")):
        with pytest.raises(import_package.UsageError,
                           match=rf"^--registry {re.escape(str(given))}: .*{words}"):
            import_("--registry", str(given))
    assert import_("--registry", str(registry)).registry == registry.resolve()
    assert import_().registry is None
    with pytest.raises(import_package.UsageError, match=r"is not an absolute path"):
        import_("--registry", "relative")


def test_an_http_start_that_names_no_workspace_is_an_invalid_request_on_both_routes(
        monkeypatch):
    """Codex's answer 4 (2026-12-15): an empty ``data_dir`` answered 422 from
    POST /training/start and 409 from POST /training/finetune. It is an
    invalid request on both (422); 409 stays for a conflict with a job's
    state. Nothing is started."""
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes.training import router
    from src.api.services import training_manager as tm
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    monkeypatch.setattr(tm.TrainingManager, "_spawn_locked",
                        lambda *a, **k: pytest.fail("a start without a workspace spawned"))
    monkeypatch.setattr("src.api.routes.training.training_manager", tm.TrainingManager())
    operator_mode(monkeypatch)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    http = TestClient(app, base_url=OPERATOR_BASE_URL)
    for data_dir in ("", "  "):
        for path, body in (("/api/v1/training/start",
                            {"data_dir": data_dir, "learning_stage": "base"}),
                           ("/api/v1/training/finetune",
                            {"data_dir": data_dir, "finetune_from": "x.pt",
                             "tasks": ["disease"]})):
            answer = http.post(path, json=body)
            assert answer.status_code == 422, (path, answer.text)
            assert answer.json()["detail"].startswith(tm.NO_WORKSPACE), answer.text
