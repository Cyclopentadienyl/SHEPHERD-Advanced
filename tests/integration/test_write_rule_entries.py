"""Every writing entry keeps the one write rule (Codex's rule of 2026-12-16, Design A §8.2).

**The rule** (docs/CONFIG_AUTHORITY.md, the note of 2026-12-16; `server_settings.write_apart`):
a write for a data location's purpose is allowed only where Settings would allow that
folder. The same settings and the same real place give the same answer from every entry:
a command by name or by path, the demo's default, a service job and a WebUI handler.

What this module holds, and only this (Codex's guide: a test records the entry, its
purpose and its cases; the rule's decision table is tests/unit/test_write_rule.py's):

- `ENTRIES`, every entry that writes into a data location: its id, the purpose of its
  write and how it runs (a command by hand, the service function the WebUI calls, a
  WebUI handler in process). Each runs here **once with the folders apart**, where its
  output must exist, and **once with the protected folder set at the write's place**
  (`CONFLICT`: set by a variable at start, not in effect, but where the row says "in
  effect"), and where the entry takes a place of its own, **once with an explicit path
  inside the source files or the transfer folder**, the folders apart (`PATHS`). A
  conflict run gets the answer `EXIT` types for it, words that name both places (or, for
  the two entries whose words name no path, both folders) and Settings › Data locations,
  and the protected folder's tree unchanged, with no stray file anywhere in the data
  folders (no lock file, no staging, no record of a refused write).
- **The guard** (`test_every_writing_entry_is_listed`): every job type the runner knows
  has a service row, and every program under scripts/ is an entry here or is in
  `NOT_A_DATA_WRITE` with its reason, so a new script or job type fails until it is
  classified.
- **A service child keeps its folders** (`test_a_service_child_keeps_its_folders_after_the_
  settings_change`): a Get started through the service, the saved settings changed so the
  same folders now conflict, the child still writes where it was told; the same command by
  hand, with a ``--progress-file``, is compared with the settings and refused (BACKLOG 107).

Shared module fixtures keep it short: the session's demo workspace with its 1-epoch CPU base
and disease child (`trained_disease_child`), one committed generated cohort measured once,
the four source fixtures in a source store, and one package of the workspace.

Module: tests/integration/test_write_rule_entries.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

# The service's app state put back after every test, as for the unit tests: the CUDA
# serving entry loads and stops, or is refused, in this process (S5-T1).
from tests.fixtures.app_state import _app_state_flags_are_per_test  # noqa: F401

pytest.importorskip("torch")
pytest.importorskip("pronto")
pytest.importorskip("gradio")

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
FIXTURE = REPO / "tests" / "fixtures" / "sources"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
BUILD_ARGS = ["--mondo-path", FIXTURE / "mondo.obo", "--hpo-path", FIXTURE / "hp.obo",
              "--phenotype-hpoa-path", FIXTURE / "phenotype.hpoa",
              "--genes-to-phenotype-path", FIXTURE / "genes_to_phenotype.txt",
              "--generate-samples", "--num-train", "200", "--num-val", "50",
              "--val-disease-fraction", "0.2", "--sample-seed", "42", "--feature-dim", "64"]
ENDED = ("completed", "failed", "cancelled", "stopped", "interrupted")

#: The data locations, by key, and the variable that sets each at start.
W, R, INTAKE, S, T = "workspaces_root", "registry", "intake_dir", "sources_dir", "transfer_dir"
VARIABLE = {W: "SHEPHERD_WORKSPACES_ROOT", R: "SHEPHERD_REGISTRY", INTAKE: "SHEPHERD_INTAKE_DIR",
            S: "SHEPHERD_SOURCES_DIR", T: "SHEPHERD_TRANSFER_DIR"}
FOLDER = {W: "W", R: "R", INTAKE: "I", S: "S", T: "T"}

WORKSPACE = "ws"
LABEL = "gen-val"

# --------------------------------------------------------------------------- the entries
#: **Every entry that writes into a data location**: (entry id, the purpose of its write,
#: how it runs). "command" is a program under scripts/ run by hand, "service" the service
#: function the WebUI's start calls, "page" a WebUI handler that writes in process.
ENTRIES = [
    ("build --workspace NAME", W, "command build_knowledge_graph.py"),
    ("build --workspace PATH", W, "command build_knowledge_graph.py"),
    ("Datasets › Build workspace", W, "service workspace_builds.start_build"),
    ("setup_demo", W, "command setup_demo.py"),
    ("setup_demo --output-dir", W, "command setup_demo.py"),
    ("setup_demo --train-model", W, "command setup_demo.py"),
    ("train_model --workspace NAME", W, "command train_model.py"),
    ("train_model --data-dir", W, "command train_model.py"),
    ("Training › Start", W, "service training_manager.start_training"),
    ("Fine-tune › Start", W, "service training_manager.start_finetune"),
    ("measure_scorer --record", W, "command measure_scorer.py"),
    ("Test › Start with Record", W, "service test_page.start_test_run"),
    ("record_evaluation", W, "command record_evaluation.py"),
    ("Test › Register", W, "page test_page.register_selected"),
    ("import_package", W, "command import_package.py"),
    ("import_package --progress-file", W, "command import_package.py"),
    ("Datasets › Import package", W, "service packages.start_import"),
    ("derive_task_fixture", W, "command derive_task_fixture.py"),
    ("CUDA serving", W, "service pipeline.run_reload"),
    ("Settings › Create suggested folder", W, "page data_locations.create_folder"),
    ("measure_scorer --cohort", R, "command measure_scorer.py"),
    ("Test › Start", R, "service test_page.start_test_run"),
    ("record_evaluation, usage entry", R, "command record_evaluation.py"),
    ("Test › Register, usage entry", R, "page test_page.register_selected"),
    ("Test › Add note", R, "page test_page.add_note"),
    ("import_cohort --commit", R, "command import_cohort.py"),
    ("Evaluation data › Import", R, "page evaluation_import.import_version"),
    ("acquire_sources", S, "command acquire_sources.py"),
    ("acquire_sources --progress-file", S, "command acquire_sources.py"),
    ("Sources › Get", S, "service source_acquisition.start"),
    ("export_package", T, "command export_package.py"),
    ("export_package --progress-file", T, "command export_package.py"),
    ("Datasets › Export package", T, "service packages.start_export"),
]

#: **The conflict each entry is run in**: the variable set at start, and the folder of the
#: site it is set at (the write's place, or a folder around it). Each protected folder is
#: then set and not in effect, refused by its own reader for that overlap, while the
#: write's own folder stays in effect there; "in effect" marks the one row whose protected
#: folder is in effect (BACKLOG G11's configuration).
CONFLICT = {
    "build --workspace NAME": ("SHEPHERD_TRANSFER_DIR", "W"),
    "build --workspace PATH": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Datasets › Build workspace": ("SHEPHERD_TRANSFER_DIR", "W"),
    "setup_demo": ("SHEPHERD_TRANSFER_DIR", "W"),
    "setup_demo --output-dir": ("SHEPHERD_TRANSFER_DIR", "W"),
    "setup_demo --train-model": ("SHEPHERD_TRANSFER_DIR", "W"),
    "train_model --workspace NAME": ("SHEPHERD_TRANSFER_DIR", "W"),
    "train_model --data-dir": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Training › Start": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Fine-tune › Start": ("SHEPHERD_TRANSFER_DIR", "W"),
    "measure_scorer --record": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Test › Start with Record": ("SHEPHERD_TRANSFER_DIR", "W"),
    "record_evaluation": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Test › Register": ("SHEPHERD_TRANSFER_DIR", "W"),
    "import_package": ("SHEPHERD_SOURCES_DIR", "W"),
    "import_package --progress-file": ("SHEPHERD_SOURCES_DIR", "W"),
    "Datasets › Import package": ("SHEPHERD_SOURCES_DIR", "W"),
    "derive_task_fixture": ("SHEPHERD_TRANSFER_DIR", "W"),
    "CUDA serving": ("SHEPHERD_TRANSFER_DIR", "W"),
    "Settings › Create suggested folder": ("SHEPHERD_TRANSFER_DIR", "home/SHEPHERD-data",
                                           "in effect"),
    "measure_scorer --cohort": ("SHEPHERD_SOURCES_DIR", "R"),
    "Test › Start": ("SHEPHERD_SOURCES_DIR", "R"),
    "record_evaluation, usage entry": ("SHEPHERD_SOURCES_DIR", "R"),
    "Test › Register, usage entry": ("SHEPHERD_SOURCES_DIR", "R"),
    "Test › Add note": ("SHEPHERD_SOURCES_DIR", "R"),
    "import_cohort --commit": ("SHEPHERD_SOURCES_DIR", "R"),
    "Evaluation data › Import": ("SHEPHERD_SOURCES_DIR", "R"),
    "acquire_sources": ("SHEPHERD_TRANSFER_DIR", "S"),
    "acquire_sources --progress-file": ("SHEPHERD_TRANSFER_DIR", "S"),
    "Sources › Get": ("SHEPHERD_TRANSFER_DIR", "S"),
    # The transfer folder is the newest data location: the source files folder set
    # around the whole site holds the workspaces folder, so it is not in effect, and the
    # transfer folder inside it stays in effect.
    "export_package": ("SHEPHERD_SOURCES_DIR", "."),
    "export_package --progress-file": ("SHEPHERD_SOURCES_DIR", "."),
    "Datasets › Export package": ("SHEPHERD_SOURCES_DIR", "."),
}

#: **An explicit path inside the source files or the transfer folder**, the folders apart:
#: the protected folder, and where in it the entry is told to write.
PATHS = {
    "build --workspace PATH": ("S", "by-path"),
    "setup_demo --output-dir": ("T", "demo"),
    "train_model --data-dir": ("T", "pkg-ws"),
    "measure_scorer --record": ("T", "pkg-ws"),
    "record_evaluation": ("T", "pkg-ws"),
    "derive_task_fixture": ("S", "ws-in-s"),
    "acquire_sources": ("T", "inside"),
    "acquire_sources --progress-file": ("T", "inside"),
    "export_package": ("S", "inside"),
    "export_package --progress-file": ("S", "inside"),
    "import_package": ("S", "inside"),
    "import_package --progress-file": ("S", "inside"),
}

#: **The answer of a refused write**, by entry: a command's exit code (1, or 2 for the
#: package and source commands, each entry's code for its other refusals: BACKLOG 108), a
#: service's ``success`` False ("not started"), a page's refusal ("refused"). The two
#: usage-entry rows register (exit 0, the page's True): the evaluation record goes beside
#: the checkpoint, in the workspaces folder, which is apart; only the registry's usage
#: entry is refused, said as a note (registration.py: "the usage history was not written").
EXIT = {
    "build --workspace NAME": 1, "build --workspace PATH": 1,
    "Datasets › Build workspace": "not started",
    "setup_demo": 1, "setup_demo --output-dir": 1, "setup_demo --train-model": 1,
    "train_model --workspace NAME": 1, "train_model --data-dir": 1,
    "Training › Start": "not started", "Fine-tune › Start": "not started",
    "measure_scorer --record": 1, "Test › Start with Record": "not started",
    "record_evaluation": 1, "Test › Register": "refused",
    "import_package": 2, "import_package --progress-file": 2,
    "Datasets › Import package": "not started",
    "derive_task_fixture": 1, "CUDA serving": "refused",
    "Settings › Create suggested folder": "refused",
    "measure_scorer --cohort": 1, "Test › Start": "not started",
    "record_evaluation, usage entry": 0, "Test › Register, usage entry": "registered",
    "Test › Add note": "refused", "import_cohort --commit": 1,
    "Evaluation data › Import": "refused",
    "acquire_sources": 2, "acquire_sources --progress-file": 2, "Sources › Get": "not started",
    "export_package": 2, "export_package --progress-file": 2,
    "Datasets › Export package": "not started",
}

#: The entries whose refusal names the two folders and no path: the CUDA serving refusal is
#: kept as the not-serving record (src/api/routes/pipeline.py), and the evaluation import
#: shows the registry's words with the server's paths redacted (D7).
NAMES_ONLY = {"CUDA serving", "Evaluation data › Import"}

#: The rows whose other writes go on: the registration writes its evaluation record beside
#: the checkpoint, in the workspaces folder, which is apart from the source files folder.
OTHER_WRITES_GO_ON = {"record_evaluation, usage entry", "Test › Register, usage entry"}

#: **Every program under scripts/ that writes into no data location**, with its reason
#: (the inventory's §2, DECISION D5 for an operator-named report file).
NOT_A_DATA_WRITE = {
    "audit_checkpoint_family.py": "an operator-named report file (--output) only",
    "audit_generator_fidelity.py": "an operator-named report file (--output) only",
    "audit_split_feasibility.py": "an operator-named report file (--output) only",
    "audit_split_overlap.py": "an operator-named report file (--output) only",
    "benchmark_attention.py": "nothing written: it prints a timing",
    "build_index.py": "operator-named index and embedding files (--output, "
                      "--export-embeddings) only",
    "debug_voyager_windows.py": "a temporary directory only",
    "deployment_settings.py": "nothing written: it prints the settings in effect",
    "export_results.py": "an operator-named export file (--output) only, or stdout",
    "launch/shep_launch.py": "its own state directory (instance, logs) and desktop entry; "
                             "the service it starts writes through the service rows",
    "post_install_verify.py": "nothing written: it prints checks",
    "probe_deployment.py": "its own work directory and settings file (--work-dir, --report)",
    "validate_installation.py": "nothing written: environment checks",
    "validate_pyg_ext.py": "nothing written: import checks",
}

#: The service row of each job type the runner starts (`training_manager.JOB_TYPES`).
SERVICE_ROWS = {
    "training": ("Training › Start", "Fine-tune › Start"),
    "test": ("Test › Start", "Test › Start with Record"),
    "sources": ("Sources › Get",),
    "build": ("Datasets › Build workspace",),
    "package_export": ("Datasets › Export package",),
    "package_import": ("Datasets › Import package",),
}

ENTRY = {entry: (purpose, how) for entry, purpose, how in ENTRIES}


# --------------------------------------------------------------------------- the world
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(root: Path) -> dict:
    """Every path under `root` with its bytes' digest (a folder: None); {} when absent."""
    root = Path(root)
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): (_sha(p) if p.is_file() and not p.is_symlink() else None)
            for p in sorted(root.rglob("*"))}


@pytest.fixture(scope="module")
def world(tmp_path_factory, trained_disease_child):
    """What every site copies: the session's demo workspace with its base and disease
    child filed under ``runs/gatv2`` (as the server lists them), a results registry with
    one committed generated cohort (the workspace's val split, `LABEL`) measured once by
    the disease child (one kept report), the four source fixtures in a source store, one
    package of the workspace, and the import folder's files."""
    from src.evaluation.package_transfer import ExportRequest, export_package
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from tests.fixtures.trained_children import BASE_RUN, CHILD_RUNS

    home = tmp_path_factory.mktemp("write-rule-world").resolve()
    workspace = Path(shutil.copytree(trained_disease_child["data_dir"], home / WORKSPACE))
    runs = {"base": BASE_RUN, "disease": CHILD_RUNS["disease"]}
    for name, run in runs.items():
        source = Path(trained_disease_child[name]).parent.parent
        shutil.copytree(source, workspace / "runs" / "gatv2" / run)
    child = workspace / "runs" / "gatv2" / runs["disease"] / "checkpoints" / "last.pt"
    registry = home / "registry"
    registry.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(VARIABLE[R], str(registry))
        for variable in (VARIABLE[S], VARIABLE[T], VARIABLE[INTAKE]):
            patch.delenv(variable, raising=False)
        sys.path.insert(0, str(SCRIPTS))
        import import_cohort
        import measure_scorer

        generated = ["--kind", "generated", "--registry", str(registry), "--data-dir",
                     str(workspace), "--label", LABEL, "--role", "val"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert import_cohort.main(generated) == 0, out.getvalue()
        preview = re.search(r"Preview id: ([0-9a-f]{16})", out.getvalue()).group(1)
        with contextlib.redirect_stdout(io.StringIO()):
            assert import_cohort.main([*generated, "--commit", preview]) == 0
            assert measure_scorer.main(["--mode", "disease", "--checkpoint", str(child),
                                        "--data-dir", str(workspace), "--cohort", LABEL,
                                        "--registry", str(registry), "--device", "cpu"]) == 0
    (report,) = sorted((registry / "versions" / LABEL / "reports").glob("*/report.json"))
    store = home / "sources"
    store.mkdir()
    kept = acquire(store, [AcquireItem(role=role, method="server_file", path=FIXTURE / name)
                           for role, name in FILES.items()],
                   job_id="sources-20261216-000000-a1a1a1", policy=None)
    assert all(result.kept for result in kept), kept
    digests = {entry.role: entry.sha256 for entry in source_store.list_store(store)}
    transfer = home / "transfer"
    transfer.mkdir()
    fingerprint = _sha(workspace / "split_manifest.json")
    package = export_package(ExportRequest(
        transfer_dir=transfer, device=os.stat(transfer).st_dev, name="pkg1",
        contents="workspace", workspace_dir=workspace, workspace_name=WORKSPACE,
        fingerprint=fingerprint, runs=(), model=None, sources_dir=None, sources={},
        job_id="package_export-20261216-000000-e1e1e1", registry=None), progress=None).path
    intake = home / "intake"
    intake.mkdir()
    shutil.copyfile(FIXTURE / "hp.obo", intake / "hp.obo")
    return SimpleNamespace(home=home, workspace=workspace, registry=registry, store=store,
                           digests=digests, transfer=transfer, intake=intake,
                           fingerprint=fingerprint, runs=runs,
                           report=report.relative_to(registry),
                           package_sha=_sha(package / "shepherd-package.json"))


class Site(SimpleNamespace):
    """One deployment's folders under `top`: W, R, I, S, T apart, X outside every one,
    and `home`, the account's home (the suggested folders' parent)."""

    def at(self, where: str) -> Path:
        return (self.top / where).resolve()

    def child(self) -> Path:
        return self.W / WORKSPACE / "runs" / "gatv2" / self.world.runs["disease"] / \
            "checkpoints" / "last.pt"

    def base(self) -> Path:
        return self.W / WORKSPACE / "runs" / "gatv2" / self.world.runs["base"] / \
            "checkpoints" / "last.pt"

    def data(self) -> dict:
        """The data folders' trees, by path (the account's home is not one: a command's
        caches), but for the suggested folders' parent there."""
        trees = [self.top / name for name in ("W", "R", "I", "S", "T", "X")]
        return {str(root / path): digest for root in [*trees, self.home / "SHEPHERD-data"]
                for path, digest in _digest(root).items()}


@pytest.fixture
def site(world, tmp_path, monkeypatch):
    """A site whose five data locations are set apart by variables at start, the world
    copied in: the workspace (W/ws), the registry (R), the package (T/pkg1) and the import
    folder's file (I/hp.obo); the source files folder starts empty (the service build's
    row copies the store in: `_prepare`). The service's runner is one of the test's own,
    its job records open, as the service opens them at start."""
    import src.api.services.training_manager as tm
    from src.api.services import packages, source_acquisition, workspace_builds
    from src.utils.job_progress import job_records_directory
    from src.webui.components import served_status

    top = (tmp_path / "site").resolve()
    folders = {name: top / name for name in ("W", "R", "I", "S", "T", "X", "home")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    shutil.copytree(world.workspace, folders["W"] / WORKSPACE)
    shutil.copytree(world.registry, folders["R"], dirs_exist_ok=True)
    shutil.copytree(world.transfer, folders["T"], dirs_exist_ok=True)
    shutil.copytree(world.intake, folders["I"], dirs_exist_ok=True)
    for key, name in FOLDER.items():
        monkeypatch.setenv(VARIABLE[key], str(folders[name]))
    monkeypatch.setenv("HOME", str(folders["home"]))
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(served_status, "read_status", lambda: (None, "not read"))
    manager = tm.TrainingManager()
    manager.open_records(job_records_directory())
    monkeypatch.setattr(tm, "training_manager", manager)
    for module in (workspace_builds, source_acquisition, packages):
        monkeypatch.setattr(module, "training_manager", manager)
    yield Site(top=top, world=world, manager=manager, monkeypatch=monkeypatch, **folders)
    for job in list(manager._last.values()):
        if job.process is not None and job.process.poll() is None:
            job.process.kill()
            job.process.wait(timeout=30)
        job.done.wait(30)


class Outcome(NamedTuple):
    """What an entry answered: its `answer` (an exit code, or a service's or a page's
    answer), its `words`, the `place` it would write (named in a refusal) and the path
    `made` that holds its output when it is written."""

    answer: Any
    words: str
    place: Path
    made: Path


# --------------------------------------------------------------------------- how each runs
def _cli(site: Site, script: str, *args: Any) -> tuple:
    """The program by hand, with this interpreter, from a folder outside every data
    location, in the environment the test set: its exit code and its output."""
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                          cwd=str(site.X), env={**os.environ, "PYTHONPATH": str(REPO)},
                          capture_output=True, text=True, timeout=900)
    return proc.returncode, proc.stdout + proc.stderr


def _wait(manager, reply: dict, seconds: float = 600) -> dict:
    """A started job, waited for: the reply with the job's end; a refusal as it came."""
    if not reply.get("success") or "job_id" not in reply:
        return reply
    deadline = time.monotonic() + seconds
    while True:
        status = manager.job_status(reply["job_id"])
        if status is not None and status["status"] in ENDED:
            assert status["status"] == "completed", status.get("error")
            return reply
        assert time.monotonic() < deadline, f"the job did not end: {status}"
        time.sleep(0.2)


def _service(site: Site, reply: dict) -> tuple:
    reply = _wait(site.manager, reply)
    return ("started" if reply.get("success") else "not started"), str(reply.get("error") or "")


def _page(done: Any, words: Any) -> tuple:
    return ("done" if done else "refused"), str(words or "")


def _place(site: Site, case: str, default: Path) -> Path:
    """The entry's own place: its default, or the explicit path inside the source files or
    the transfer folder of its `PATHS` row."""
    return default if case != "path" else site.at(PATHS[site.entry][0]) / PATHS[site.entry][1]


def _copied_workspace(site: Site, case: str) -> Path:
    """The workspace an entry that takes a workspace by path is given: W/ws, or a copy of
    it inside the protected folder for the path case (a workspace inside a package)."""
    if case != "path":
        return site.W / WORKSPACE
    return site.prepared


def _build_name(site, case):
    code, out = _cli(site, "build_knowledge_graph.py", "--workspace", "new", *BUILD_ARGS)
    return Outcome(code, out, site.W / "new", site.W / "new" / "split_manifest.json")


def _build_path(site, case):
    target = _place(site, case, site.X / "by-path")
    if case == "conflict":
        target = site.W / "by-path"
    code, out = _cli(site, "build_knowledge_graph.py", "--workspace", target, *BUILD_ARGS)
    return Outcome(code, out, target, target / "split_manifest.json")


def _build_service(site, case):
    from src.api.services import workspace_builds

    form = workspace_builds.BuildForm("by-service", sources=dict(site.world.digests),
                                      feature_dim=64, num_train=200, num_val=50,
                                      val_disease_fraction=0.2, sample_seed=42)
    # The start compares the folder the job is given, the workspaces folder.
    return Outcome(*_service(site, workspace_builds.start_build(form)), site.W,
                   site.W / "by-service" / "split_manifest.json")


def _demo(site, case):
    code, out = _cli(site, "setup_demo.py")
    return Outcome(code, out, site.W / "demo", site.W / "demo" / "split_manifest.json")


def _demo_output_dir(site, case):
    target = _place(site, case, site.X / "demo-out")
    if case == "conflict":
        target = site.W / "demo-out"
    code, out = _cli(site, "setup_demo.py", "--output-dir", target)
    return Outcome(code, out, target, target / "split_manifest.json")


def _demo_trained(site, case):
    # The workspace is judged before the GPU lock is taken (fix round 1, F2), so the words
    # name it, not the lock.
    code, out = _cli(site, "setup_demo.py", "--train-model", "--epochs", "1", "--device", "cpu")
    return Outcome(code, out, site.W / "demo", site.W / "demo" / "runs")


def _train_name(site, case):
    code, out = _cli(site, "train_model.py", "--stage", "base", "--workspace", WORKSPACE,
                     "--epochs", "1", "--device", "cpu", "--run-name", "by-name")
    return Outcome(code, out, site.W / ".shepherd-gpu.lock", site.W / WORKSPACE / "runs")


def _train_path(site, case):
    workspace = _copied_workspace(site, case)
    code, out = _cli(site, "train_model.py", "--stage", "base", "--data-dir", workspace,
                     "--epochs", "1", "--device", "cpu", "--run-name", "by-path")
    # ``--data-dir`` is judged before the GPU lock is taken (fix round 1, F2): the words
    # name the workspace, in the workspaces folder or in a package alike.
    return Outcome(code, out, workspace, workspace / "runs")


def _train_service(site, case):
    from src.api.services.training_manager import start_from_one_reading

    config = {"data_dir": str(site.W / WORKSPACE), "learning_stage": "base", "device": "cpu",
              "num_epochs": 1, "run_name": "service"}
    reply = start_from_one_reading(lambda: site.manager.start_training(
        config, expected_dataset_fingerprint=site.world.fingerprint))
    if reply.get("success"):
        assert site.manager._last["training"].done.wait(600), "the run did not end"
        assert site.manager.job_status(reply["job_id"])["status"] == "completed"
    return Outcome("started" if reply.get("success") else "not started",
                   str(reply.get("error") or ""), site.W / ".shepherd-gpu.lock",
                   site.W / WORKSPACE / "runs")


def _finetune_service(site, case):
    from scripts.setup_demo import demo_task_training
    from src.api.services.training_manager import FinetuneInputs, start_from_one_reading

    settings = {**demo_task_training()["disease"], "num_epochs": 1}
    inputs = FinetuneInputs(data_dir=str(site.W / WORKSPACE), finetune_from=str(site.base()),
                            tasks=("disease",), expected_parent_sha256=_sha(site.base()),
                            device="cpu", run_name="service", settings=settings)
    reply = start_from_one_reading(lambda: site.manager.start_finetune(
        inputs, expected_dataset_fingerprint=site.world.fingerprint))
    if reply.get("success"):
        deadline = time.monotonic() + 600
        while any(child["status"] in ("queued", "running", "stopping")
                  for child in site.manager._finetune.describe()["children"]):
            assert time.monotonic() < deadline, site.manager._finetune.describe()
            time.sleep(0.2)
        (child,) = site.manager._finetune.describe()["children"]
        assert child["status"] == "completed", child
    return Outcome("started" if reply.get("success") else "not started",
                   str(reply.get("error") or ""), site.W / ".shepherd-gpu.lock",
                   site.W / WORKSPACE / "runs")


def _measure_record(site, case):
    checkpoint = (_copied_workspace(site, case) / site.child().relative_to(site.W / WORKSPACE)
                  if case == "path" else site.child())
    code, out = _cli(site, "measure_scorer.py", "--mode", "disease", "--cohort", LABEL,
                     "--data-dir", checkpoint.parents[4], "--checkpoint", checkpoint,
                     "--device", "cpu", "--record")
    return Outcome(code, out, checkpoint, checkpoint.parent / "evaluations.json")


def _measure_cohort(site, case):
    code, out = _cli(site, "measure_scorer.py", "--mode", "disease", "--cohort", LABEL,
                     "--workspace", WORKSPACE, "--checkpoint", site.child(), "--device", "cpu")
    return Outcome(code, out, site.R / "versions" / LABEL, site.R / "versions" / LABEL /
                   "reports")


def _test_lists(site):
    from src.webui.components import test_page as tp
    from tests.fixtures.operator_access import operator_request

    request = operator_request(site.monkeypatch)
    page = tp.read_page(request)
    models = tp.read_models(WORKSPACE, request)
    (item,) = [i for i in models["items"]
               if (i["run"], i["filename"]) == (site.world.runs["disease"], "last.pt")]
    return tp, request, page, models, tp.item_key(item)


def _test_start(site, record: bool):
    tp, request, page, models, key = _test_lists(site)
    reply = tp.start_test_run(page, models, WORKSPACE, LABEL, key, record, False, request,
                              protocol="disease", manager=site.manager)
    if reply.get("success"):
        assert site.manager._last["test"].done.wait(600), "the run did not end"
        assert site.manager.job_status(reply["job_id"])["status"] == "completed"
    return "started" if reply.get("success") else "not started", str(reply.get("error") or "")


def _test_start_r(site, case):
    return Outcome(*_test_start(site, False), site.R / "versions" / LABEL / "reports",
                   site.R / "versions" / LABEL / "reports")


def _test_start_w(site, case):
    # The start checks the evaluation record's place first (E3), named by the checkpoint.
    return Outcome(*_test_start(site, True), site.child(),
                   site.child().parent / "evaluations.json")


def _record_evaluation(site, case):
    checkpoint = (_copied_workspace(site, case) / site.child().relative_to(site.W / WORKSPACE)
                  if case == "path" else site.child())
    code, out = _cli(site, "record_evaluation.py", "--report", site.R / site.world.report,
                     "--checkpoint", checkpoint)
    return Outcome(code, out, checkpoint.parent / "evaluations.json",
                   checkpoint.parent / "evaluations.json")


def _record_usage(site, case):
    code, out = _cli(site, "record_evaluation.py", "--report", site.R / site.world.report,
                     "--checkpoint", site.child())
    return Outcome(code, out, site.R / "versions" / LABEL / "reports",
                   site.R / "versions" / LABEL / "reports" / "usage.jsonl")


def _register(site):
    from src.webui.components import test_page as tp

    tp_, request, page, models, _key = _test_lists(site)
    reports = tp.read_reports(LABEL)
    (run,) = reports["runs"]
    return tp.register_selected(page, reports, models, WORKSPACE, run["run_id"], request)


def _register_w(site, case):
    done, words = _register(site)
    return Outcome(*_page(done, words), site.child().parent / "evaluations.json",
                   site.child().parent / "evaluations.json")


def _register_r(site, case):
    done, words = _register(site)
    return Outcome("registered" if done else "refused", str(words),
                   site.R / "versions" / LABEL / "reports",
                   site.R / "versions" / LABEL / "reports" / "usage.jsonl")


def _add_note(site, case):
    from src.webui.components import test_page as tp
    from tests.fixtures.operator_access import operator_request

    reports = tp.read_reports(LABEL)
    (run,) = reports["runs"]
    done, words = tp.add_note(reports, run["run_id"], "tester", "a note",
                              operator_request(site.monkeypatch))
    return Outcome(*_page(done, words), site.R / "versions" / LABEL / "reports",
                   site.R / "versions" / LABEL / "reports" / "notes.jsonl")


def _import_cohort(site, case):
    code, out = _cli(site, "import_cohort.py", "--kind", "generated", "--workspace", WORKSPACE,
                     "--label", "gen-val-2", "--role", "val", "--commit", site.prepared)
    # The command's own folders are compared first: its registry, in effect.
    return Outcome(code, out, site.R, site.R / "versions" / "gen-val-2")


def _evaluation_import(site, case):
    from src.webui.components import evaluation_import as ev
    from tests.fixtures.operator_access import operator_request

    request = operator_request(site.monkeypatch)
    form = ev.ImportForm(ev.GENERATED, WORKSPACE, role="val", label="gen-val-2")
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    done, words, _label = ev.import_version(preview, form, None, request)
    return Outcome(*_page(done, words), site.R / "versions", site.R / "versions" / "gen-val-2")


def _acquire(site, case, *more):
    folder = _place(site, case, site.S)
    args = ("--sources-dir", folder) if case == "path" else ()
    code, out = _cli(site, "acquire_sources.py", *args, *more, f"hpo={site.I / 'hp.obo'}")
    return Outcome(code, out, folder, folder / "hpo")


def _acquire_progress(site, case):
    return _acquire(site, case, "--progress-file", site.home / "by-hand.progress.json")


def _get_service(site, case):
    from src.api.services import source_acquisition

    reply = source_acquisition.start([source_acquisition.RequestItem(
        "hpo", "server_file", intake_name="hp.obo")])
    return Outcome(*_service(site, reply), site.S, site.S / "hpo")


def _export(site, case, *more):
    transfer = _place(site, case, site.T)
    args = ("--transfer-dir", transfer) if case == "path" else ()
    code, out = _cli(site, "export_package.py", *args, "--device", os.stat(site.T).st_dev,
                     "--name", "pkg2", "--contents", "workspace", "--workspace-name", WORKSPACE,
                     "--workspace-dir", site.W / WORKSPACE, "--fingerprint",
                     site.world.fingerprint, *more)
    return Outcome(code, out, transfer, transfer / "pkg2" / "shepherd-package.json")


def _export_progress(site, case):
    return _export(site, case, "--progress-file", site.home / "by-hand.progress.json")


def _export_service(site, case):
    from src.api.services import packages

    reply = packages.start_export(packages.ExportForm(WORKSPACE, "pkg-service", False))
    return Outcome(*_service(site, reply), site.T,
                   site.T / "pkg-service" / "shepherd-package.json")


def _import(site, case, *more):
    root = _place(site, case, site.W)
    args = ("--workspaces-root", root) if case == "path" else ()
    code, out = _cli(site, "import_package.py", "--package-dir", site.T / "pkg1",
                     "--manifest-sha256", site.world.package_sha, "--name", "imported", *args,
                     *more)
    return Outcome(code, out, root, root / "imported" / "split_manifest.json")


def _import_progress(site, case):
    return _import(site, case, "--progress-file", site.home / "by-hand.progress.json")


def _import_service(site, case):
    from src.api.services import packages

    preview = packages.preview_import("pkg1")
    form = packages.ImportForm(package="pkg1", manifest_sha256=preview._manifest.sha256,
                               name="by-service", into=None)
    return Outcome(*_service(site, packages.start_import(form)), site.W,
                   site.W / "by-service" / "split_manifest.json")


def _derive(site, case):
    workspace = _copied_workspace(site, case)
    code, out = _cli(site, "derive_task_fixture.py", "--data-dir", workspace)
    return Outcome(code, out, workspace, workspace / "derived" / "gene_fixture")


def _serving(site, case):
    import src.api.main as api
    from tests.fixtures.serving_lifecycle import (
        StubBuilds,
        checkpoint,
        fake_cuda,
        reload,
        served_workspace,
    )

    for name in ("pipeline", "kg", "_current_data_dir", "_current_checkpoint_path"):
        site.monkeypatch.setattr(api.app_state, name, None)
    fake_cuda(site.monkeypatch)
    builds = StubBuilds().install(site.monkeypatch)
    workspace = served_workspace(site.home / "served")
    answer = reload(workspace, checkpoint(workspace, "a"), "cuda")
    if answer.success:
        from src.api.routes.pipeline import PipelineStopRequest, run_stop

        assert run_stop(PipelineStopRequest()).released
    else:
        assert builds.calls == []
    return Outcome("done" if answer.success else "refused", str(answer.message),
                   site.W / ".shepherd-gpu.lock", site.W / ".shepherd-gpu.lock")



def test_the_service_state_is_put_back_after_each_entry(request):
    """S5-T1 (Codex's review of 1301de18): the CUDA serving entry loads and stops, or is
    refused, in this process, and the not-serving record it left (``stopped`` or
    ``load_refused``) was read as their own by two later serving tests in the same
    process. This module takes the fixture that puts the service's state back after
    every unit test (tests/fixtures/app_state.py), not a copy of its fields."""
    assert "_app_state_flags_are_per_test" in request.fixturenames

def _create_folder(site, case):
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT
    from src.webui.components.data_locations import create_folder

    path, words = create_folder(KEY_WORKSPACES_ROOT)
    target = site.home / "SHEPHERD-data" / "workspaces"
    return Outcome(*_page(path is not None, words), target, target)


#: How each entry runs (`ENTRIES`' third column, as code).
RUN: dict[str, Callable[[Site, str], Outcome]] = {
    "build --workspace NAME": _build_name,
    "build --workspace PATH": _build_path,
    "Datasets › Build workspace": _build_service,
    "setup_demo": _demo,
    "setup_demo --output-dir": _demo_output_dir,
    "setup_demo --train-model": _demo_trained,
    "train_model --workspace NAME": _train_name,
    "train_model --data-dir": _train_path,
    "Training › Start": _train_service,
    "Fine-tune › Start": _finetune_service,
    "measure_scorer --record": _measure_record,
    "Test › Start with Record": _test_start_w,
    "record_evaluation": _record_evaluation,
    "Test › Register": _register_w,
    "import_package": _import,
    "import_package --progress-file": _import_progress,
    "Datasets › Import package": _import_service,
    "derive_task_fixture": _derive,
    "CUDA serving": _serving,
    "Settings › Create suggested folder": _create_folder,
    "measure_scorer --cohort": _measure_cohort,
    "Test › Start": _test_start_r,
    "record_evaluation, usage entry": _record_usage,
    "Test › Register, usage entry": _register_r,
    "Test › Add note": _add_note,
    "import_cohort --commit": _import_cohort,
    "Evaluation data › Import": _evaluation_import,
    "acquire_sources": _acquire,
    "acquire_sources --progress-file": _acquire_progress,
    "Sources › Get": _get_service,
    "export_package": _export,
    "export_package --progress-file": _export_progress,
    "Datasets › Export package": _export_service,
}


def _prepare(site: Site, entry: str, case: str) -> None:
    """What an entry needs before it runs, made with the folders apart: the build's
    source files in the store, no workspace of the package's dataset for an import, for
    the path case the folder named (a folder a command
    takes must exist) or a workspace inside the protected folder (a workspace inside a
    package), and the import's preview id (the commit's argument)."""
    site.entry = entry
    site.prepared = None
    if entry == "Datasets › Build workspace":
        shutil.copytree(site.world.store, site.S, dirs_exist_ok=True)
    if "mport package" in entry or entry.startswith("import_package"):
        # The package's dataset is a new workspace here, not one to add to.
        shutil.rmtree(site.W / WORKSPACE)
    if case == "path" and entry in ("train_model --data-dir", "measure_scorer --record",
                                    "record_evaluation", "derive_task_fixture"):
        protected, name = PATHS[entry]
        site.prepared = Path(shutil.copytree(site.W / WORKSPACE, site.at(protected) / name))
    if case == "path" and entry.startswith(("acquire_sources", "export_package",
                                            "import_package")):
        protected, name = PATHS[entry]
        (site.at(protected) / name).mkdir()
    if entry == "import_cohort --commit":
        code, out = _cli(site, "import_cohort.py", "--kind", "generated", "--workspace",
                         WORKSPACE, "--label", "gen-val-2", "--role", "val")
        assert code == 0, out
        site.prepared = re.search(r"Preview id: ([0-9a-f]{16})", out).group(1)


def _conflict(site: Site, entry: str) -> Path:
    """The protected folder set at the write's place by a variable at start (`CONFLICT`):
    the folder it is set at."""
    variable, where, *_origin = CONFLICT[entry]
    at = site.at(where)
    at.mkdir(parents=True, exist_ok=True)
    site.monkeypatch.setenv(variable, str(at))
    return at


def _protected(entry: str) -> str:
    """The data location the conflict sets (by its variable)."""
    variable = CONFLICT[entry][0]
    return next(key for key, name in VARIABLE.items() if name == variable)


def _cases():
    rows = []
    for entry, _purpose, _how in ENTRIES:
        for case in ("apart", "conflict") + (("path",) if entry in PATHS else ()):
            rows.append(pytest.param(entry, case, id=f"{entry}-{case}"))
    return rows


@pytest.mark.parametrize("entry, case", _cases())
def test_each_writing_entry_writes_only_where_settings_would_allow_its_folder(site, entry,
                                                                            case):
    """One entry, one case: with the folders apart its output is written; with the
    protected folder set at the write's place (or an explicit path inside the source files
    or transfer folder) it answers as `EXIT` says, its words name both places and the fix
    in Settings, and the protected folder, and every data folder, is unchanged."""
    from src.config.server_settings import FIELD_NAMES

    _prepare(site, entry, case)
    if case == "conflict":
        protected = _conflict(site, entry)
    elif case == "path":
        protected = site.at(PATHS[entry][0])
    before = site.data()
    protected_before = _digest(protected) if case != "apart" else None

    outcome = RUN[entry](site, case)

    after = site.data()
    # One line per run, for a reader of the run's output (``-s``): what the entry said.
    print(f"ENTRY {entry} | {case} | {outcome.answer} | "
          f"{' '.join(outcome.words.split())[-700:]}".replace(str(site.top), "<site>"))
    if case == "apart":
        assert outcome.answer in (0, "started", "done", "registered"), outcome.words[-3000:]
        assert outcome.made.exists(), (outcome.made, outcome.words[-2000:])
        assert _under(after, outcome.made) != _under(before, outcome.made), outcome.made
        return
    expected = EXIT[entry]
    assert outcome.answer == expected, outcome.words[-3000:]
    words = outcome.words
    assert "Settings › Data locations" in words, words[-3000:]
    if entry in NAMES_ONLY:
        purpose, _how = ENTRY[entry]
        for key in (purpose, _protected(entry)):
            assert FIELD_NAMES[key].removeprefix("the ") in words, (key, words[-3000:])
        assert str(site.top) not in words
    else:
        assert str(protected) in words, (str(protected), words[-3000:])
        assert str(outcome.place) in words, (str(outcome.place), words[-3000:])
    assert _digest(protected) == protected_before, "the protected folder changed"
    if entry not in OTHER_WRITES_GO_ON:
        # No GPU lock file either: ``train_model.py --data-dir`` judges its workspace before
        # it takes the lock (fix round 1, F2; until then the lock was left in the
        # workspaces folder, its own place, DECISION D7).
        assert after == before, sorted(set(after.items()) ^ set(before.items()))


def _under(snapshot: dict, path: Path) -> dict:
    """The part of a `Site.data` snapshot at or under `path`."""
    return {p: d for p, d in snapshot.items() if p == str(path) or p.startswith(f"{path}/")}


# --------------------------------------------------------------------------- the guard
def test_every_writing_entry_is_listed():
    """Every job type the runner starts has a service row here, and every program under
    scripts/ is an entry here or is in `NOT_A_DATA_WRITE` with its reason, never both: a
    new script or job type fails this test until it is classified."""
    from src.api.services.training_manager import JOB_TYPES

    ids = [entry for entry, _purpose, _how in ENTRIES]
    assert len(ids) == len(set(ids))
    assert set(RUN) == set(ids) == set(CONFLICT) == set(EXIT)
    assert set(PATHS) <= set(ids) and NAMES_ONLY <= set(ids) and OTHER_WRITES_GO_ON <= set(ids)
    assert set(SERVICE_ROWS) == set(JOB_TYPES), sorted(set(JOB_TYPES) ^ set(SERVICE_ROWS))
    for job_type, rows in SERVICE_ROWS.items():
        for row in rows:
            assert ENTRY[row][1].startswith("service "), (job_type, row)
    commands = {how.split()[1] for _entry, _purpose, how in ENTRIES if how.startswith("command ")}
    scripts = {str(path.relative_to(SCRIPTS)) for path in SCRIPTS.rglob("*.py")}
    assert not commands & set(NOT_A_DATA_WRITE), sorted(commands & set(NOT_A_DATA_WRITE))
    assert scripts == commands | set(NOT_A_DATA_WRITE), (
        f"not classified: {sorted(scripts - commands - set(NOT_A_DATA_WRITE))}; "
        f"listed but gone: {sorted((commands | set(NOT_A_DATA_WRITE)) - scripts)}")
    assert all(reason.strip() for reason in NOT_A_DATA_WRITE.values())
    for job_type in JOB_TYPES.values():
        script = Path(job_type.script).name
        assert script in commands, (job_type.name, script)


# --------------------------------------------------------------------------- a service child
def test_a_service_child_keeps_its_folders_after_the_settings_change(site):
    """**The real runner path** (DECISION D3): a Get started through the service, with its
    folders apart and checked in the start's one reading. Just before its child starts,
    the saved settings change so that the transfer folder is set at the source files
    folder the job was given. The child, which its record and its parent prove the runner
    started, keeps the folder it was told and writes the source file there. The same
    command by hand, with a ``--progress-file``, is compared with the settings and refused
    (exit 2, BACKLOG 107), nothing written."""
    import json

    import src.api.services.training_manager as tm
    from src.api.services import source_acquisition
    from src.config.deployment_settings import ENV_SETTINGS_FILE, FORMAT, KEY_TRANSFER_DIR

    site.monkeypatch.delenv(VARIABLE[T])
    saved = Path(os.environ[ENV_SETTINGS_FILE])
    assert not saved.exists()
    real = tm.subprocess.Popen
    changed = []

    def popen(*args, **kwargs):
        # The settings saved by hand while the start is on its way (a Save would refuse
        # this value): the transfer folder is the source files folder.
        values = {KEY_TRANSFER_DIR: str(site.S)}
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"format": FORMAT, "applied": values, "saved": values,
                                     "applied_at": "2026-12-16T00:00:00Z",
                                     "saved_at": "2026-12-16T00:00:00Z"}))
        changed.append(args[0])
        return real(*args, **kwargs)

    site.monkeypatch.setattr(tm.subprocess, "Popen", popen)
    reply = source_acquisition.start([source_acquisition.RequestItem(
        "hpo", "server_file", intake_name="hp.obo")])
    assert reply["success"], reply
    _wait(site.manager, reply)
    assert changed and "acquire_sources.py" in str(changed[0])
    stored = sorted(p.name for p in (site.S / "hpo").iterdir())
    assert stored == [_sha(site.I / "hp.obo")]
    site.monkeypatch.setattr(tm.subprocess, "Popen", real)

    from src.config import server_settings

    assert not server_settings.transfer_directory().available
    shutil.rmtree(site.S / "hpo")
    before = _digest(site.S)
    for more in ((), ("--progress-file", str(site.home / "by-hand.progress.json"))):
        code, out = _cli(site, "acquire_sources.py", "--sources-dir", site.S, *more,
                         f"hpo={site.I / 'hp.obo'}")
        assert code == 2, out[-2000:]
        assert f"the transfer folder {site.S} (set, not in effect)" in out, out[-2000:]
        assert _digest(site.S) == before
