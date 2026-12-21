"""A workspace build as a data job: the service, the runner and a real child.

The Datasets round (T04; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.8, §5.4). Datasets › Workspaces' **Build workspace** is
`src.api.services.workspace_builds.start_build`: it checks the form, resolves
each chosen file in the source store once, and starts the build CLI in the
job runner's data slot (`TrainingManager.start_data_job`). These tests run it
for real: the four synthetic source files (`tests/fixtures/sources/`) are got
into a real source store by the real acquisition, the runner starts the real
`scripts/build_knowledge_graph.py`, and the published workspace is read by
the real consumers. Where a test must hold the child at one point (a cancel,
a SIGKILL, an orphaned child), the runner starts the same script through a
small driver that waits at the build's verify step; nothing else differs.

Module: tests/integration/test_workspace_build_job.py
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
FIXTURE = REPO / "tests" / "fixtures" / "sources"
SCRIPT = REPO / "scripts" / "build_knowledge_graph.py"
ROLES = ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
ENDED = ("completed", "failed", "cancelled", "interrupted")

#: The build CLI, held at its verify step until a file appears: the same
#: script, run as itself (`runpy`), with the one function it calls there
#: wrapped. READY and GO name the files, from the environment the runner
#: passes on.
DRIVER = textwrap.dedent('''
    import os, runpy, sys, time
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    import src.evaluation.workspace_check as check
    real = check.verify_workspace
    ready, go = Path(os.environ["BUILD_TEST_READY"]), Path(os.environ["BUILD_TEST_GO"])
    def held(directory):
        ready.write_text(str(directory))
        while not go.exists():
            time.sleep(0.05)
        return real(directory)
    check.verify_workspace = held
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A workspaces folder and a source files folder in effect (by their
    variables, as a service started with them reads them), the four fixture
    files kept in the source store by the real acquisition, and a runner of
    the test's own behind the build service."""
    import src.api.services.training_manager as tm
    import src.api.services.workspace_builds as workspace_builds
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy

    root = tmp_path / "workspaces"
    sources = tmp_path / "sources"
    intake = tmp_path / "picked"
    for directory in (root, sources, intake):
        directory.mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    items = []
    for role in ROLES:
        shutil.copyfile(FIXTURE / FILES[role], intake / FILES[role])
        items.append(AcquireItem(role=role, method="server_file", path=intake / FILES[role]))
    results = acquire(sources, items, job_id="sources-20261129-000000-abcdef",
                      policy=DestinationPolicy())
    assert all(result.kept for result in results), results
    digests = {entry.role: entry.sha256 for entry in source_store.list_store(sources)}
    manager = tm.TrainingManager()
    monkeypatch.setattr(workspace_builds, "training_manager", manager)
    yield {"root": root, "sources": sources, "digests": digests, "manager": manager,
           "tmp": tmp_path}
    for job in list(manager._last.values()):
        if job.process is not None and job.process.poll() is None:
            job.process.kill()
            job.process.wait(timeout=30)
        job.done.wait(30)


def _form(world, name="fixture", **overrides):
    from src.api.services.workspace_builds import BuildForm

    values = dict(name=name, sources=dict(world["digests"]), feature_dim=64, num_train=200,
                  num_val=50, val_disease_fraction=0.2, sample_seed=42)
    values.update(overrides)
    return BuildForm(**values)


def _wait(manager, job_id: str, seconds: float = 180.0) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        status = manager.job_status(job_id)
        if status is not None and status["status"] in ENDED:
            return status
        assert time.monotonic() < deadline, f"the build did not end: {status}"
        time.sleep(0.1)


def _log(manager, job_id: str) -> str:
    return "\n".join(manager.get_log("build", job_id=job_id).get("lines") or [])


def _hidden(root: Path) -> list:
    return sorted(p.name for p in Path(root).iterdir() if p.name.startswith("."))


def _contract(workspace: Path) -> dict:
    """What a workspace is, as content: the four graph digests and both
    cohorts the manifest binds, its allocation, and the dataset record (its
    sources by role, filename, digest and declared version). Timestamps (the
    build record) are not part of it."""
    manifest = json.loads((workspace / "split_manifest.json").read_text())
    record = json.loads((workspace / "kg.provenance.json").read_text())
    return {"artifacts": manifest["artifacts"], "allocation": manifest["allocation"],
            "sources": sorted((e["role"], e["filename"], e["digest"], e["declared_version"])
                              for e in record["sources"]),
            "origin": record["origin"], "kg_digest": record["kg_digest"]}


#: Each role's path flag: a build job never names a file by one (KG K01, 2026-12-20).
PATH_FLAGS = ("--mondo-path", "--hpo-path", "--phenotype-hpoa-path", "--genes-to-phenotype-path",
              "--expect-sha256", "--external-dir")


def _cli(*args, cwd=None):
    """The build command as an operator runs it, in this process's environment (the world's folders)."""
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=str(cwd or REPO),
                          capture_output=True, text=True, timeout=600)


def _by_source(digests):
    return [arg for role in ROLES for arg in ("--source", f"{role}={digests[role]}")]


BUDGET = ["--feature-dim", "64", "--generate-samples", "--num-train", "200", "--num-val", "50",
          "--val-disease-fraction", "0.2", "--sample-seed", "42"]


def _record_but_the_time(workspace: Path) -> dict:
    record = json.loads((workspace / "workspace_build.json").read_text())
    record.pop("built_at")
    return record


# ---------------------------------------------------------------------------
def test_the_build_job_and_the_cli_publish_the_same_workspace(world, monkeypatch, capsys):
    """A11, A20: the fixture's four files, kept in the store, built through
    `start_build` (a real child of the runner) and through the CLI by hand
    from the same files. Both are published whole, both pass the full
    workspace check and the server's listing, and their content is the same
    (graph digests, cohorts, allocation, dataset record).

    **One resolution** (KG K01 commit 2, BACKLOG 123, 2026-12-20; the K01-K03
    design, D1.2-D1.4): the job is given the store by ``--sources-dir`` and each
    file by ``--source`` and the form's digest, never a path flag
    (`workspace_builds.build_job_args`), and its record keeps each file's path
    as before; its build record equals a CLI ``--source`` build's but for the
    time, each file named ``store`` with its receipts' facts; a build that names
    its files by path records ``path`` and no receipt, and says so after its
    summary."""
    from scripts.build_knowledge_graph import NAMED_BY_PATH, build_knowledge_graph
    from src.api.services import server_lists
    from src.api.services.workspace_builds import BuildForm, build_job_args, start_build
    from src.evaluation.workspace_check import verify_workspace

    manager, root = world["manager"], world["root"]
    starts = []
    real_start = manager.start_data_job
    monkeypatch.setattr(manager, "start_data_job",
                        lambda kind, **kwargs: starts.append(kwargs) or real_start(kind, **kwargs))
    started = start_build(_form(world))
    assert started["success"], started
    [given] = starts
    assert given["args"] == build_job_args(root / "fixture", world["sources"], world["digests"],
                                           _form(world))
    assert given["args"][:4] == ["--workspace", str(root / "fixture"), "--sources-dir",
                                 str(world["sources"])]
    assert not set(PATH_FLAGS) & set(given["args"]), given["args"]
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", (status, _log(manager, started["job_id"]))
    assert status["progress"]["stage"] == "published"
    assert status["inputs"]["workspaces_root"] == str(root)
    assert BuildForm.from_inputs(status["inputs"]) == _form(world), "Build again would differ"

    built = root / "fixture"
    _, cohorts, _, record = verify_workspace(built)
    assert (record.binding, record.origin) == ("verified", "files")
    assert cohorts.verified == ("train", "val")
    listed = {item.name: item for item in server_lists.list_workspaces().items}
    assert "fixture" in listed and _hidden(root) == []

    assert sorted(status["inputs"]["files"]) == sorted(ROLES), "the record keeps each file's path"
    sources = json.loads((built / "workspace_build.json").read_text())["sources"]
    assert {role: (entry["named_by"], entry["sha256"], [r["method"] for r in entry["receipts"]])
            for role, entry in sources["roles"].items()} == {
        role: ("store", world["digests"][role], ["server_file"]) for role in ROLES}
    assert str(world["tmp"]) not in json.dumps(sources), "no path in the record the list answers"

    by_source = _cli("--workspace", world["tmp"] / "by-source" / "fixture", "--sources-dir",
                     world["sources"], *_by_source(world["digests"]), *BUDGET)
    assert by_source.returncode == 0, by_source.stderr[-3000:]
    assert "Built from files named by path" not in by_source.stdout
    assert _record_but_the_time(world["tmp"] / "by-source" / "fixture") == _record_but_the_time(built)

    by_hand = world["tmp"] / "by-hand" / "fixture"
    paths = {role: server_lists.resolve_source(role, digest)
             for role, digest in world["digests"].items()}
    capsys.readouterr()
    build_knowledge_graph(
        external_dir=world["tmp"], workspace=by_hand, generate_samples=True,
        num_train=200, num_val=50, val_disease_fraction=0.2, sample_seed=42, feature_dim=64,
        mondo_path=paths["mondo"], hpo_path=paths["hpo"],
        phenotype_hpoa_path=paths["phenotype_hpoa"],
        genes_to_phenotype_path=paths["genes_to_phenotype"])
    verify_workspace(by_hand)
    assert _contract(by_hand) == _contract(built)
    assert {entry[0]: entry[2] for entry in _contract(built)["sources"]} == world["digests"]
    by_path = json.loads((by_hand / "workspace_build.json").read_text())["sources"]["roles"]
    assert {role: (entry["named_by"], entry["receipts"]) for role, entry in by_path.items()} == \
        dict.fromkeys(ROLES, ("path", None))
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == NAMED_BY_PATH.format(
        roles="mondo, hpo, phenotype_hpoa, genes_to_phenotype")


@pytest.mark.parametrize("rewrite", [
    # An edit the parser reads as an annotation file still.
    lambda data: data.replace(b"Dravet syndrome", b"Dravet Syndrome", 1),
    # An edit that leaves no annotation row (no HPO term in its column), which
    # the parse refuses on its own (SRC-R3): the changed file is still said
    # first, because the bytes the build read are not the ones chosen.
    lambda data: data.replace(b"\tHP:", b"\tXP:"),
], ids=["still-an-annotation-file", "no-annotation-row-left"])
def test_a_store_file_rewritten_after_it_was_chosen_is_refused(world, rewrite):
    """A12 (the Datasets path): the form names each file by its digest; a
    file rewritten in place after it was chosen is refused by the build,
    which parses the bytes and compares them with that digest, whether or
    not the new bytes would parse. Nothing is published and the job's
    staging is gone."""
    from src.api.services import server_lists
    from src.api.services.workspace_builds import start_build

    manager, root = world["manager"], world["root"]
    hpoa = server_lists.resolve_source("phenotype_hpoa", world["digests"]["phenotype_hpoa"])
    # Rewritten in place with its size kept, so the store's own size check
    # (against the receipt) passes and only the build's digest check can
    # catch it.
    hpoa.chmod(0o644)
    data = hpoa.read_bytes()
    assert b"Dravet syndrome" in data and b"\tHP:" in data
    rewritten = rewrite(data)
    assert len(rewritten) == len(data) and rewritten != data
    hpoa.write_bytes(rewritten)

    started = start_build(_form(world))
    assert started["success"], started
    status = _wait(manager, started["job_id"])

    log = _log(manager, started["job_id"])
    assert status["status"] == "failed"
    assert "is not the file chosen" in log, log
    assert "no annotation row" not in log
    assert not (root / "fixture").exists() and _hidden(root) == []


def test_a_cancel_while_the_child_starts_is_a_cancel(world):
    """A08: the runner starts the build child with SIGINT held; the child
    builds its JobProgress first, inside its cancel handler, so a cancel
    that lands while it starts ends it with its own cancelled exit (130) and
    words, before it reports a stage, stages or reads anything."""
    from src.api.services.workspace_builds import start_build

    manager, root = world["manager"], world["root"]
    started = start_build(_form(world))
    assert started["success"], started
    answer = manager.cancel_job(started["job_id"])
    status = _wait(manager, started["job_id"])

    log = _log(manager, started["job_id"])
    assert answer["success"], answer
    assert (status["status"], status["exit_code"]) == ("cancelled", 130), (status, log)
    assert "Cancelled: nothing was published" in log, log
    assert (status.get("progress") or {}).get("stage") is None, status["progress"]
    assert not (root / "fixture").exists() and _hidden(root) == []


@pytest.mark.parametrize("field,value,flag,words", [
    ("num_train", None, "--num-train", " is required and has no default"),
    ("num_val", 2.5, "--num-val", " must be an integer, got 2.5"),
    ("num_train", -1, "--num-train", " must be >= 0"),
    ("val_disease_fraction", 1.5, "--val-disease-fraction",
     " must be finite and strictly between 0 and 1"),
    ("feature_dim", 0, "--feature-dim", " must be >= 1, got 0"),
    ("sample_seed", "42", "--sample-seed", " must be an integer"),
])
def test_a_budget_out_of_its_domain_is_refused_in_the_same_words_everywhere(
        world, field, value, flag, words):
    """A14: one rule decides each phase-one problem. The form's answer beside
    the field (`check_build_form`), the runner start's refusal (`start_build`,
    which starts nothing) and the CLI's refusal carry the same words, each
    surface naming the field its own way: the service by its field, the page
    by its label, the CLI by its flag. *T08 (2026-11-30, DS-9/D3): every
    surface named the library's parameter (``val_fraction``, ``seed``,
    ``num_train`` on the page and by hand).*"""
    from scripts.build_knowledge_graph import build_knowledge_graph
    from src.api.services.workspace_builds import check_build_form, start_build
    from src.webui.components.build_form import NUMBER_NAMES

    form = _form(world, **{field: value})
    problems = check_build_form(form)
    assert list(problems) == [field] and problems[field].startswith(field + words)

    labelled = check_build_form(form, names=NUMBER_NAMES)
    assert labelled[field].startswith(NUMBER_NAMES[field] + words), labelled
    # A library caller's hint (a function to call) is no surface's to say.
    assert "train_only_allocation" not in labelled[field] + problems[field]
    started = start_build(form, names=NUMBER_NAMES)
    assert started["success"] is False and started["job_id"] is None
    assert started["problems"] == labelled and labelled[field] in started["error"]
    assert start_build(form)["problems"] == problems
    assert world["manager"].last_job("build") is None, "a job was started"

    cli = {"num_train": 200, "num_val": 50, "val_disease_fraction": 0.2, "sample_seed": 42,
           "feature_dim": 64, field: value}
    with pytest.raises(SystemExit) as refused:
        build_knowledge_graph(external_dir=FIXTURE, workspace=world["tmp"] / "cli",
                              generate_samples=True, mondo_path=FIXTURE / "mondo.obo",
                              hpo_path=FIXTURE / "hp.obo", **cli)
    # The CLI's refusal is the build's own phase one (review of wt/build,
    # BUILD-R4): the same field's same words, carried by its BuildRefused.
    from src.kg.workspace_build import BuildRefused

    cause = refused.value.__cause__
    assert isinstance(cause, BuildRefused), cause
    assert list(cause.problems) == [field] and cause.problems[field].startswith(flag + words)
    assert cause.fields[field] == problems[field][len(field):], cause.fields
    assert str(refused.value) == str(cause)
    assert not (world["tmp"] / "cli").exists()


def test_the_cli_says_every_phase_one_problem_a_taken_name_among_them(tmp_path):
    """Review of wt/build (BUILD-R4, 2026-11-29): the CLI checked its budgets
    on its own, ahead of the build's phase one, so a taken name and every
    other field problem went unsaid, only the first bad budget was named,
    and the refusal carried no `BuildRefused` (no reason, no problems).
    It is now the build's phase one, whole."""
    from scripts.build_knowledge_graph import build_knowledge_graph
    from src.kg.workspace_build import BuildRefused

    taken = tmp_path / "taken"
    taken.mkdir()
    with pytest.raises(SystemExit) as refused:
        build_knowledge_graph(external_dir=FIXTURE, workspace=taken, generate_samples=True,
                              num_train=None, num_val=-1, feature_dim=0,
                              mondo_path=FIXTURE / "mondo.obo", hpo_path=FIXTURE / "hp.obo")
    cause = refused.value.__cause__
    assert isinstance(cause, BuildRefused), cause
    assert cause.reason == "name_taken"
    assert sorted(cause.problems) == ["feature_dim", "name", "num_train", "num_val"]
    assert str(refused.value) == str(cause)
    assert list(taken.iterdir()) == []


@pytest.mark.parametrize("where", ["a name that is not one", "no workspaces folder"])
def test_every_field_problem_is_said_whatever_the_name_and_the_folder(tmp_path, monkeypatch,
                                                                      where):
    """Review of wt/build (BUILD-R3, 2026-11-29): the build's number checks
    ran only once the workspaces folder was there and the name was valid, so
    a bad name (or the zero-setup state, no folder) hid every numeric
    field's problem until it was fixed. They need no target, and are said
    in one round whatever the name and the folder are, in the same words."""
    from src.api.services.workspace_builds import BuildForm, check_build_form

    root, sources = tmp_path / "workspaces", tmp_path / "sources"
    sources.mkdir()
    root.mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    numbers = dict(feature_dim=0, num_train=None, num_val=-1, val_disease_fraction=1.5,
                   sample_seed="x")
    reference = check_build_form(BuildForm(name="okname", sources={}, **numbers))
    assert set(numbers) <= set(reference)

    name = "okname"
    if where == "a name that is not one":
        name = "My Workspace"
    else:
        root.rmdir()
    problems = check_build_form(BuildForm(name=name, sources={}, **numbers))
    assert {field: problems.get(field) for field in numbers} == {
        field: reference[field] for field in numbers}
    assert ("name" if where == "a name that is not one" else "workspaces_root") in problems


def test_a_name_that_is_not_a_workspace_name_or_is_taken_is_refused(world):
    from src.api.services.workspace_builds import NAME_RULE, check_build_form

    assert check_build_form(_form(world, name="My Workspace"))["name"].endswith(NAME_RULE)
    assert check_build_form(_form(world, name=".hidden"))["name"].endswith(NAME_RULE)
    (world["root"] / "taken").mkdir()
    assert "already there" in check_build_form(_form(world, name="taken"))["name"]
    assert check_build_form(_form(world, sources={}))["mondo"] == "Choose a ready MONDO file."


def test_budgets_too_small_for_the_allocation_are_refused_before_the_publish(world):
    """A14: the allocation's minimums are known once the graph is built; the
    build refuses them then, in the shared coverage words, and publishes
    nothing. *Review of wt/build (BUILD-R7, 2026-11-29):* a Datasets build
    names the budgets as its form does (``num_train``, the words its other
    budget problems use), not by the CLI's flags, which the form does not
    have."""
    from src.api.services.workspace_builds import start_build

    manager, root = world["manager"], world["root"]
    started = start_build(_form(world, num_train=2))
    status = _wait(manager, started["job_id"])

    log = _log(manager, started["job_id"])
    assert status["status"] == "failed"
    assert "num_train is 2, which cannot cover the 4 diseases allocated to training" in log, log
    assert "--num-train" not in log
    assert not (root / "fixture").exists() and _hidden(root) == []
    # T08 (2026-11-30, DS-9/D3): the child says which field its refusal is about, in its
    # progress, so the page names it by its label ("Train samples"), not "num_train".
    assert status["progress"]["refused"] == {"num_train": (
        " is 2, which cannot cover the 4 diseases allocated to training. Every allocated "
        "disease must receive at least one sample.")}, status["progress"]


# ---------------------------------------------------------------------------
# A child held at its verify step
# ---------------------------------------------------------------------------
@pytest.fixture
def held(world, monkeypatch, tmp_path):
    """The runner's ``build`` job type starting the build CLI through the
    driver that holds it at its verify step (same script, same arguments)."""
    import src.api.services.training_manager as tm

    driver = tmp_path / "held_build.py"
    driver.write_text(DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    row = tm.JOB_TYPES["build"]
    monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
        row.name, row.noun, row.none_running, str(driver), row.stopped_status,
        resource=row.resource))
    ready, go = tmp_path / "ready", tmp_path / "go"
    monkeypatch.setenv("BUILD_TEST_READY", str(ready))
    monkeypatch.setenv("BUILD_TEST_GO", str(go))
    return {"ready": ready, "go": go}


def _until(path: Path, seconds: float = 180.0) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.05)


def test_a_cancel_in_the_middle_of_the_build_leaves_nothing(world, held):
    """A13, A08: Cancel build while the workspace is written and not yet
    checked: the child takes the SIGINT, removes its staging and exits 130;
    the job reads cancelled; nothing is published."""
    from src.api.services.workspace_builds import start_build

    manager, root = world["manager"], world["root"]
    started = start_build(_form(world))
    assert started["success"], started
    _until(held["ready"])
    staging = Path(held["ready"].read_text())
    assert staging.parent == root and staging.name == f".build-{started['job_id']}"
    assert (staging / "kg.json").is_file()

    answer = manager.cancel_job(started["job_id"])
    status = _wait(manager, started["job_id"])

    assert answer["success"], answer
    assert (status["status"], status["exit_code"]) == ("cancelled", 130)
    assert not (root / "fixture").exists() and _hidden(root) == []


def test_a_sigkilled_build_child_is_cleaned_up_by_the_runner(world, held):
    """A13: a child killed outright (SIGKILL) removes nothing itself; the
    runner removes the staging the job owns, by the root its record holds,
    once the process group is gone. Nothing is published."""
    from src.api.services.workspace_builds import start_build

    manager, root = world["manager"], world["root"]
    started = start_build(_form(world))
    _until(held["ready"])
    staging = Path(held["ready"].read_text())
    assert staging.is_dir()
    os.kill(manager._slots["data"].process.pid, signal.SIGKILL)
    status = _wait(manager, started["job_id"])

    assert status["status"] == "failed" and status["exit_code"] == -signal.SIGKILL
    assert not staging.exists(), "the runner left the job's staging"
    assert not (root / "fixture").exists() and _hidden(root) == []


#: A stand-in for the service: it starts the build child as the runner does
#: (its pid named in `OWNER_ENV`, a progress file, a job id) and then waits to
#: be killed.
SERVICE = textwrap.dedent('''
    import os, subprocess, sys, time
    sys.path.insert(0, {repo!r})
    from src.utils.job_progress import OWNER_ENV
    child = subprocess.Popen([sys.executable, *sys.argv[1:]],
                             env={{**os.environ, OWNER_ENV: str(os.getpid())}},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(child.pid, flush=True)
    time.sleep(600)
''')


def _gone(pid: int, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while Path(f"/proc/{pid}").exists():
        status = Path(f"/proc/{pid}/status").read_text() if Path(f"/proc/{pid}").exists() else ""
        if "State:\tZ" in status:
            return
        assert time.monotonic() < deadline, f"process {pid} did not end"
        time.sleep(0.05)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_build_child_whose_service_died_publishes_nothing(world, held, tmp_path):
    """A10, a really orphaned child: the service that started the build is
    SIGKILLed while the build is written and not yet checked. When the child
    goes on, its parent check before the publish sees that its parent is not
    the service any more: it removes its staging and exits, and nothing is
    published (the next service start marks its record interrupted)."""
    root = world["root"]
    job_id = "build-20261129-000000-0a0b0c"
    target, staging = root / "fixture", root / f".build-{job_id}"
    paths = {role: str(world["sources"] / role / digest / FILES[role])
             for role, digest in world["digests"].items()}
    args = [str(tmp_path / "held_build.py"), "--workspace", str(target),
            "--mondo-path", paths["mondo"], "--hpo-path", paths["hpo"],
            "--phenotype-hpoa-path", paths["phenotype_hpoa"],
            "--genes-to-phenotype-path", paths["genes_to_phenotype"],
            "--generate-samples", "--num-train", "200", "--num-val", "50",
            "--val-disease-fraction", "0.2", "--feature-dim", "64",
            "--job-id", job_id, "--progress-file", str(tmp_path / f"{job_id}.progress.json")]
    service = subprocess.Popen([sys.executable, "-c", SERVICE.format(repo=str(REPO)), *args],
                               stdout=subprocess.PIPE, text=True)
    try:
        child = int(service.stdout.readline())
        _until(held["ready"])
        assert Path(held["ready"].read_text()) == staging and staging.is_dir()
        service.kill()
        service.wait(timeout=30)
        held["go"].touch()
        _gone(child)
    finally:
        if service.poll() is None:
            service.kill()
            service.wait()
    assert not target.exists(), "an orphaned build published"
    assert not staging.exists(), "an orphaned build left its staging"
    progress = json.loads((tmp_path / f"{job_id}.progress.json").read_text())
    assert progress["stage"] != "published"


def test_sources_dir_names_the_folder_source_resolves_in(world, monkeypatch, tmp_path):
    """KG K01 commit 2 (2026-12-20; the K01-K03 design, D1.2): ``--source`` resolves in the folder
    ``--sources-dir`` names, not in the one in effect; without the flag, in the one in effect, as before.
    ``--sources-dir`` without ``--source``, or naming a folder its rule refuses, is refused with exit 2 before
    anything is read or written."""
    empty = tmp_path / "another-sources"
    empty.mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(empty))
    named = _cli("--workspace", tmp_path / "named" / "fixture", "--sources-dir", world["sources"],
                 *_by_source(world["digests"]), *BUDGET)
    assert named.returncode == 0, named.stderr[-3000:]
    in_effect = _cli("--workspace", tmp_path / "in-effect" / "fixture", *_by_source(world["digests"]),
                     *BUDGET)
    assert in_effect.returncode == 1 and "--source mondo: no mondo file with the digest" in in_effect.stderr
    assert not (tmp_path / "in-effect").exists()

    alone = _cli("--workspace", tmp_path / "alone" / "fixture", "--sources-dir", world["sources"],
                 "--mondo-path", FIXTURE / "mondo.obo", *BUDGET)
    assert alone.returncode == 2 and "give --source ROLE=SHA256 with it" in alone.stderr, alone.stderr
    for folder in ("relative/sources", tmp_path / "not-there"):
        refused = _cli("--workspace", tmp_path / "refused" / "fixture", "--sources-dir", folder,
                       *_by_source(world["digests"]), *BUDGET)
        assert refused.returncode == 2 and refused.stderr.startswith(f"--sources-dir {folder}: "), \
            refused.stderr
        assert "Nothing was read or written." in refused.stderr and "Traceback" not in refused.stderr
    assert not (tmp_path / "alone").exists() and not (tmp_path / "refused").exists()


#: The build command with every stat of one folder refused in its own process (``os.stat``, which
#: `Path.stat` calls): ``EACCES`` with a marker as its text, the folder and the marker from the
#: environment the runner passes on (K01-P1-3).
REFUSED_CHECK_DRIVER = textwrap.dedent('''
    import errno, os, runpy, sys
    sys.path.insert(0, {repo!r})
    target, marker = os.environ["BUILD_TEST_REFUSED"], os.environ["BUILD_TEST_MARKER"]
    real = os.stat
    def stat(path, *args, **kwargs):
        try:
            hit = os.path.abspath(os.fsdecode(path)) == target
        except (TypeError, ValueError):
            hit = False
        if hit:
            raise PermissionError(errno.EACCES, marker, os.fsdecode(path))
        return real(path, *args, **kwargs)
    os.stat = stat
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


def test_a_sources_dir_whose_check_the_system_refuses_is_said_by_its_class(world, monkeypatch,
                                                                          tmp_path):
    """**K01-P1-3** (BACKLOG 123, 2026-12-21, after the N3 merge `0dee47b4`): ``--sources-dir`` naming a
    folder whose check the system refuses ended the command with "… cannot be checked (PermissionError:
    <strerror>). The account that runs this must …" (`server_settings._error_reason`, through
    `command_folder`), the words a build job's record keeps as its last output and the Datasets page
    leads a failed build with. Now, at every exit: the stage, the class in our words and the class's
    step (`system_refusals`), exit 2, nothing read or written. The exception is in the log once (the
    runner keeps a logged traceback as one line naming its type), never in the command's own words, the
    job's status or the page. The service's own reading of the folder works here: the child's check is
    the one refused, as when the folder is refused after the service resolved it."""
    import src.api.services.training_manager as tm
    from src.api.services.workspace_builds import start_build
    from src.utils.logger import SAID_MARK, TRACEBACK_MARK
    from src.webui.components import build_form as bf

    marker = "K01P13_BUILD_SOURCES_DIR_CHECK"
    folder = world["sources"]
    driver = tmp_path / "refusing_check.py"
    driver.write_text(REFUSED_CHECK_DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    monkeypatch.setenv("BUILD_TEST_REFUSED", str(folder))
    monkeypatch.setenv("BUILD_TEST_MARKER", marker)
    said = (f"--sources-dir {folder}: the source files folder {folder} cannot be checked (permission "
            "to check it is denied). Ask the administrator to check the file's permissions, then try "
            "again. Nothing was read or written.")

    done = subprocess.run([sys.executable, str(driver), "--workspace", str(tmp_path / "by-hand" / "w"),
                           "--sources-dir", str(folder), *_by_source(world["digests"]), *BUDGET],
                          cwd=str(REPO), capture_output=True, text=True, timeout=600)
    assert done.returncode == 2, done.stderr[-3000:]
    lines = done.stderr.strip().splitlines()
    assert lines[-1] == said, lines[-1]
    # Fix round 4 (the fourth probe's I, 2026-12-21): the traceback is marked as said
    # (`SAID_MARK`), so a job's tail keeps it for the service log alone.
    assert [line for line in lines if marker in line and not line.startswith(SAID_MARK)] == [], \
        "the system's text only in the log's traceback, marked as said"
    assert not any(line.startswith(TRACEBACK_MARK) for line in lines)
    assert not (tmp_path / "by-hand").exists()

    row = tm.JOB_TYPES["build"]
    monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
        row.name, row.noun, row.none_running, str(driver), row.stopped_status, resource=row.resource))
    records = tmp_path / "job-records"
    world["manager"].open_records(records)
    started = start_build(_form(world, name="refused-check"))
    assert started["success"], started
    status = _wait(world["manager"], started["job_id"])
    assert (status["status"], status["exit_code"]) == ("failed", 2), status
    assert status["error_message"].splitlines()[-1] == said, status["error_message"]
    assert bf.build_reason(status["error_message"]) == said
    page = bf.ended_html(status)
    assert "Not built: --sources-dir " in page and "(permission to check it is denied)" in page
    kept = {path.name: path.read_text(encoding="utf-8") for path in records.iterdir()}
    assert any(said in text for text in kept.values()), kept
    shown = json.dumps(status, default=str) + page + "".join(kept.values())
    assert marker not in shown and marker not in _log(world["manager"], started["job_id"])
    assert "An unexpected error" not in shown + _log(world["manager"], started["job_id"]), shown
    assert not (world["root"] / "refused-check").exists() and _hidden(world["root"]) == []


def test_a_sources_dir_that_is_a_symlink_loop_is_said_by_its_class(world, tmp_path):
    """**K01 part 2, fix round 5 (the fifth probe's F1; BACKLOG 123, 2026-12-21)**: ``--sources-dir``
    naming a symlink loop ended the command "… cannot be resolved (RuntimeError: Symlink loop from
    '<path>'). Nothing was read or written.", the words a build job's record and the build form's "Not
    built" line take. Now N3's class for the resolve and its step, as any refused resolve is said; the
    service log keeps Python's words, after the said mark."""
    from src.utils.logger import SAID_MARK

    loop = tmp_path / "loopdir"
    os.symlink(loop.name, loop)
    done = _cli("--workspace", tmp_path / "by-hand" / "w", "--sources-dir", loop,
                *_by_source(world["digests"]), *BUDGET)
    assert done.returncode == 2, done.stderr[-3000:]
    lines = done.stderr.strip().splitlines()
    assert lines[-1] == (f"--sources-dir {loop}: the source files folder {loop} cannot be resolved (the "
                         "system could not resolve it). Ask the administrator to check the service log "
                         "for the cause, then try again. Nothing was read or written."), lines[-1]
    unmarked = " ".join(line for line in lines if not line.startswith(SAID_MARK))
    assert [text for text in ("RuntimeError", "Symlink loop", "Traceback") if text in unmarked] == []
    assert not (tmp_path / "by-hand").exists()


#: The build command with the opens of some files refused in its own process (`Path.open`, which
#: `source_store.read_receipt` reads a receipt with): each path's errno, by name, and a marker as its
#: text, from the environment (P8-2).
REFUSED_OPEN_DRIVER = textwrap.dedent('''
    import errno, json, os, pathlib, runpy, sys
    sys.path.insert(0, {repo!r})
    refused, marker = json.loads(os.environ["BUILD_TEST_REFUSED_OPENS"]), os.environ["BUILD_TEST_MARKER"]
    real = pathlib.Path.open
    def opened(path, *args, **kwargs):
        if str(path) in refused:
            raise OSError(getattr(errno, refused[str(path)]), marker, str(path))
        return real(path, *args, **kwargs)
    pathlib.Path.open = opened
    sys.argv = [{script!r}, *sys.argv[1:]]
    runpy.run_path({script!r}, run_name="__main__")
''')


@pytest.mark.parametrize("errnos", [("EACCES",), ("EIO", "EACCES")], ids=["one", "two-classes"])
def test_a_stored_file_the_store_refuses_is_said_with_each_step_once_and_no_double_stop(
        world, monkeypatch, tmp_path, errnos):
    """**P8-2** (N3's probe 8, pre-existing; 2026-12-21, after the N3 merge `0dee47b4`): the one
    resolution of a stored file (`server_lists.resolve_source_entry`) kept the store's words and dropped its
    next steps (`SourceRefused.steps`), and its two readers each added a full stop of their own after the
    store's last step: the build's ``--source`` said "…then try again.. Nothing was read or written." and the
    Datasets build's check (`check_build_form`, the start's answer) "HPO: …then try again..". Now the
    refusal carries the steps (`ServerListRefused.steps`), and each reader says the facts, then each step
    once, its own sentence, as every reader of the store's words does since N3 fix round 7; never the
    system's text. One receipt refused, and two refused by two classes."""
    import errno

    from src.api.services.workspace_builds import check_build_form
    from src.config.system_refusals import NEXT_STEP, words
    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy
    from tests.fixtures.refused_reads import CLASSES

    directory = world["sources"] / "hpo" / world["digests"]["hpo"]
    if len(errnos) == 2:
        [again] = acquire(world["sources"], [AcquireItem(role="hpo", method="server_file",
                                                         path=FIXTURE / FILES["hpo"])],
                          job_id="sources-20261129-000001-abcdef", policy=DestinationPolicy())
        assert again.kept, again
    receipts = sorted(directory.glob("receipt-*.json"))
    assert len(receipts) == len(errnos)
    marker = "P8_2_" + "_".join(errnos)
    facts = "; ".join(f"the receipt {receipt.name} cannot be read ({words(CLASSES[name], 'read')})"
                      for receipt, name in zip(receipts, errnos, strict=True))
    steps = " ".join(dict.fromkeys(NEXT_STEP[CLASSES[name]] for name in errnos))
    said = f"{facts}. {steps}"

    driver = tmp_path / "refusing_open.py"
    driver.write_text(REFUSED_OPEN_DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    monkeypatch.setenv("BUILD_TEST_REFUSED_OPENS", json.dumps(
        {str(receipt): name for receipt, name in zip(receipts, errnos, strict=True)}))
    monkeypatch.setenv("BUILD_TEST_MARKER", marker)
    done = subprocess.run([sys.executable, str(driver), "--workspace", str(tmp_path / "w" / "x"),
                           "--sources-dir", str(world["sources"]), *_by_source(world["digests"]),
                           *BUDGET], cwd=str(REPO), capture_output=True, text=True, timeout=600)
    assert done.returncode == 1, done.stderr[-3000:]
    last = done.stderr.strip().splitlines()[-1]
    assert last == f"--source hpo: {said} Nothing was read or written.", last
    assert ".." not in last and ".;" not in last and marker not in last
    assert not (tmp_path / "w").exists()

    real = Path.open

    def opened(path, *args, **kwargs):
        if path in receipts:
            raise OSError(getattr(errno, errnos[receipts.index(path)]), marker, str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    problem = check_build_form(_form(world, name="refused-receipt"))["hpo"]
    assert problem == f"HPO: {said}", problem
    assert ".." not in problem and marker not in problem


def test_a_store_refusal_that_begins_after_the_start_is_said_by_its_class_alone(world, monkeypatch,
                                                                                tmp_path):
    """**K01 part 2, fix round 4 (the fourth probe's I; BACKLOG 123, 2026-12-21)**: the service's start
    resolved every stored file, then the child's own resolution was refused (the hpo receipt's read, as
    a permission change made right after the start does). The build form said the store's words, but
    the job's record, its status and its output tail held "An unexpected error, written to the service
    log … Ref: PermissionError" beside them: the store logged the refusal with its traceback unmarked
    (`source_store._refused`), so the runner's tail called it unexpected. It is marked as said
    (`logger.SAID`) now: the record and status say the store's words alone, by N3's class."""
    import src.api.services.training_manager as tm
    from src.api.services.workspace_builds import start_build
    from src.config.system_refusals import NEXT_STEP, words
    from src.webui.components import build_form as bf

    directory = world["sources"] / "hpo" / world["digests"]["hpo"]
    [receipt] = sorted(directory.glob("receipt-*.json"))
    marker = "FIX4_LATE_STORE_REFUSAL"
    driver = tmp_path / "refusing_open.py"
    driver.write_text(REFUSED_OPEN_DRIVER.format(repo=str(REPO), script=str(SCRIPT)))
    monkeypatch.setenv("BUILD_TEST_REFUSED_OPENS", json.dumps({str(receipt): "EACCES"}))
    monkeypatch.setenv("BUILD_TEST_MARKER", marker)
    row = tm.JOB_TYPES["build"]
    monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
        row.name, row.noun, row.none_running, str(driver), row.stopped_status, resource=row.resource))
    records = tmp_path / "job-records"
    world["manager"].open_records(records)
    started = start_build(_form(world, name="late-store-refusal"))
    assert started["success"], started
    status = _wait(world["manager"], started["job_id"])
    said = (f"--source hpo: the receipt {receipt.name} cannot be read ({words('permission', 'read')}). "
            f"{NEXT_STEP['permission']} Nothing was read or written.")
    assert (status["status"], status["exit_code"]) == ("failed", 1), status
    assert status["error_message"].splitlines()[-1] == said, status["error_message"]
    assert bf.build_reason(status["error_message"]) == said
    kept = "".join(path.read_text(encoding="utf-8") for path in records.iterdir())
    shown = (json.dumps(status, default=str) + _plain(bf.ended_html(status)) + kept
             + _log(world["manager"], started["job_id"]))
    assert "An unexpected error" not in shown and "Ref: PermissionError" not in shown, shown[-3000:]
    assert marker not in shown and "Errno" not in shown
    # K01 part 2, fix round 5 (the fifth probe's F5, 2026-12-21): the store's log record named the
    # receipt by its server path ("… WARNING - The receipt /…/receipt-….json cannot be read (…)."),
    # unmarked, so the record, status and tail held the path above the store's own words. The said
    # record is the service log's, its line as its traceback: drawn after `SAID_MARK`, kept out.
    # (The record's other fields hold the files and folders the job was given, as its shape has.)
    tail = _log(world["manager"], started["job_id"])
    assert str(world["sources"]) not in status["error_message"] + tail, status["error_message"]
    assert not (world["root"] / "late-store-refusal").exists() and _hidden(world["root"]) == []


def test_a_graph_export_named_by_source_advises_the_same_form_for_its_next_build(world, tmp_path):
    """**OBS-1** (2026-12-21, after the N3 merge `0dee47b4`; the K01 probe's observation, before K01 too): a
    graph export built from stored files (``--source``, ``--sources-dir``) advised, as the build that completes
    it, the path flags with each file's path in the store: a build named by path, which the next line
    (`NAMED_BY_PATH`) asks to name by ``--source`` instead. It advises the form it was named by now: each
    stored file by ``--source ROLE=SHA256``, with the ``--sources-dir`` it was given; a file named by path
    keeps its path flag (`test_workspace_producer.py`)."""
    done = _cli("--workspace", tmp_path / "graph" / "fixture", "--sources-dir", world["sources"],
                *_by_source(world["digests"]), "--feature-dim", "64")
    assert done.returncode == 0, done.stderr[-3000:]
    steps = done.stdout[done.stdout.index("Next steps:"):]
    assert "CANNOT be trained on" in done.stdout and "--generate-samples \\" in steps
    assert f"      --sources-dir {world['sources']} \\" in steps.splitlines(), steps
    for role in ROLES:
        assert f"--source {role}={world['digests'][role]}" in steps, steps
    assert not [flag for flag in PATH_FLAGS if flag in steps], steps
    assert str(world["sources"] / "hpo") not in steps and "Built from files named by path" not in done.stdout


@pytest.mark.parametrize("edit", ["job-id-holds-a-slash", "a-basis-held-alone"])
def test_a_file_the_store_lists_as_buildable_is_built_with_its_receipts_as_read(world, edit):
    """K01 fix round 3 (2026-12-21), through the service's build job and the command alike.

    - **K01-P2-2:** each receipt is named in the build record by the file it was read from
      (`source_store.Receipt.name`), never by the name a new receipt is given from its fields
      (`Receipt.file_name()`). A receipt whose job id holds "/" (a hand edit; the store lists the file as
      buildable and resolves it) made every ``--source`` build refuse at 714032b4, the service's too: "its
      roles.hpo.receipts[0].name is not a file name. Nothing has been written. Nothing was written."
    - **K01-P3-1:** a receipt holding a basis alone, with no release and no rule, reads no release, and the
      build records none (probe 3's MF6 read the basis and the build refused the section)."""
    from src.api.services.workspace_builds import start_build
    from src.kg import source_store
    from src.kg.artifacts import read_workspace_build
    from src.utils.fingerprint import file_sha256

    manager, root = world["manager"], world["root"]
    [path] = (world["sources"] / "hpo" / world["digests"]["hpo"]).glob("receipt-*.json")
    held = json.loads(path.read_text(encoding="utf-8"))
    if edit == "job-id-holds-a-slash":
        held["job_id"] = "sources-1/2"
    else:
        for name in ("release", "release_rule"):
            held.pop(name)
        held["release_basis"] = "none"
    path.chmod(0o644)
    path.write_text(json.dumps(held), encoding="utf-8")
    [entry] = [e for e in source_store.list_store(world["sources"]) if e.role == "hpo"]
    assert entry.buildable and entry.problem is None

    started = start_build(_form(world))
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", (status, _log(manager, started["job_id"]))
    built = root / "fixture"
    [receipt] = json.loads((built / "workspace_build.json").read_text())["sources"]["roles"]["hpo"]["receipts"]
    assert receipt["name"] == path.name
    if edit == "a-basis-held-alone":
        assert (receipt["release"], receipt["release_basis"], receipt["unreadable"]) == (
            None, None, ["release", "release_basis"])
    read = read_workspace_build(built, file_sha256(built / "split_manifest.json"))
    assert (read.state, read.sources_problem) == ("recorded", None)

    by_source = _cli("--workspace", world["tmp"] / "by-source" / "fixture", "--sources-dir",
                     world["sources"], *_by_source(world["digests"]), *BUDGET)
    assert by_source.returncode == 0, by_source.stderr[-3000:]
    assert _record_but_the_time(world["tmp"] / "by-source" / "fixture") == _record_but_the_time(built)


@pytest.mark.parametrize("named", ["path", "found"])
def test_a_file_whose_name_holds_a_backslash_is_built_as_768e217f_built_it(tmp_path, monkeypatch, capsys,
                                                                           named):
    """K01 fix round 4 (2026-12-21; the adversarial probe of 1889f985, F1): a Linux file name may hold a
    backslash. Named by its path flag, or found in ``--ontology-cache-dir``, an HPO file named ``hp\\copy.obo``
    made the build refuse since K01 commit 2 ("…its roles.hpo.filename is not a file name. Nothing was
    written.", with no step), while the dataset record took the same name; 768e217f built and published it
    (D1.3: the path flags stay, exit codes unchanged). The section's file name is now the dataset record's."""
    import socket

    from scripts.build_knowledge_graph import NAMED_BY_PATH, build_knowledge_graph
    from src.evaluation.workspace_check import verify_workspace
    from src.kg.artifacts import read_workspace_build
    from src.utils.fingerprint import file_sha256

    def explode(*_args, **_kwargs):
        raise AssertionError("a build of files on disk touched the network")

    for name in ("socket", "create_connection", "getaddrinfo", "gethostbyname"):
        monkeypatch.setattr(socket, name, explode, raising=False)
    files, cache, root = tmp_path / "files", tmp_path / "cache", tmp_path / "workspaces"
    for folder in (files, cache, root):
        folder.mkdir()
    for role in ROLES:
        shutil.copyfile(FIXTURE / FILES[role], files / FILES[role])
    odd = "hp\\copy.obo"
    if named == "path":
        (files / "hp.obo").rename(files / odd)
        given = {"mondo_path": files / "mondo.obo", "hpo_path": files / odd,
                 "phenotype_hpoa_path": files / "phenotype.hpoa",
                 "genes_to_phenotype_path": files / "genes_to_phenotype.txt"}
    else:
        (files / "hp.obo").rename(cache / odd)
        (files / "mondo.obo").rename(cache / "mondo.obo")
        given = {"ontology_cache_dir": cache}
    capsys.readouterr()
    build_knowledge_graph(external_dir=files, workspace=root / "fixture", generate_samples=True, num_train=200,
                          num_val=50, val_disease_fraction=0.2, sample_seed=42, feature_dim=64, **given)

    built = root / "fixture"
    _, _, _, record = verify_workspace(built)
    assert (record.binding, record.origin) == ("verified", "files")
    provenance = json.loads((built / "kg.provenance.json").read_text(encoding="utf-8"))
    assert {entry["role"]: entry["filename"] for entry in provenance["sources"]}["hpo"] == odd
    entry = json.loads((built / "workspace_build.json").read_text(encoding="utf-8"))["sources"]["roles"]["hpo"]
    assert (entry["filename"], entry["named_by"], entry["receipts"]) == (odd, named, None)
    read = read_workspace_build(built, file_sha256(built / "split_manifest.json"))
    assert (read.state, read.sources_problem) == ("recorded", None)
    assert capsys.readouterr().out.rstrip().splitlines()[-1] == NAMED_BY_PATH.format(
        roles="mondo, hpo, phenotype_hpoa, genes_to_phenotype")


def test_the_build_job_type_is_a_data_job_of_the_build_script():
    import src.api.services.training_manager as tm

    row = tm.JOB_TYPES["build"]
    assert (row.resource, row.script, row.stopped_status) == (
        tm.DATA, "scripts/build_knowledge_graph.py", "cancelled")
    assert (REPO / row.script).is_file()


def test_build_from_these_sources_builds_what_the_cli_builds_from_the_same_digests(world,
                                                                                   monkeypatch):
    """**Build from these sources…** (KG K01 commit 6, BACKLOG 123, 2026-12-21; the K01-K03
    design, D1.10; §3.6: the CLI and the UI resolve to the same receipt): a workspace the
    command built from four stored files by ``--source``; its details' Build from these
    sources… opens New workspace with the four digests its dataset record names
    (`build_form.build_from_values`, the details' own reading of the list), and the form,
    named and submitted as any other, goes through the one service (`start_build`, no new
    service). The service's build record equals a ``--source`` build's of the same name and
    digests by the command, `built_at` aside, and so do the workspaces' contents; the first
    workspace's bound files are untouched (PLAN:38, two versions side by side). Every
    download is out of reach here (the run's network is cut): a build from kept files needs
    none (PLAN:38, offline). Fails at dc3a42a0: no `build_from_values`."""
    from src.api.services.workspace_builds import start_build
    from src.webui.components import build_form as bf
    from src.webui.components import datasets_page as dsp

    manager, root = world["manager"], world["root"]
    first = _cli("--workspace", "w-a", "--sources-dir", world["sources"],
                 *_by_source(world["digests"]), *BUDGET)
    assert first.returncode == 0, first.stderr[-3000:]
    bound = {p.name: p.read_bytes() for p in (root / "w-a").iterdir() if p.is_file()}
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    data = bf.fresh_files(dsp.read_datasets())
    row = next(x for x in data["rows"] if x["name"] == "w-a")
    assert "Build from these sources…" in dsp.sources_group_html(data, row, allowed=True)
    values = bf.build_from_values(data, row)
    assert {role: values[role] for role in ROLES} == world["digests"]
    values.update(name="w-b", num_train=200, num_val=50, val_disease_fraction=0.2, sample_seed=42,
                  feature_dim=64)
    started = start_build(bf.form_of(values), names=bf.NUMBER_NAMES)
    assert started["success"], started
    status = _wait(manager, started["job_id"])
    assert status["status"] == "completed", (status, _log(manager, started["job_id"]))
    by_cli = _cli("--workspace", world["tmp"] / "cli" / "w-b", "--sources-dir", world["sources"],
                  *_by_source(world["digests"]), *BUDGET)
    assert by_cli.returncode == 0, by_cli.stderr[-3000:]
    assert _record_but_the_time(root / "w-b") == _record_but_the_time(world["tmp"] / "cli" / "w-b")
    assert _contract(root / "w-b") == _contract(root / "w-a")
    assert {p.name: p.read_bytes() for p in (root / "w-a").iterdir() if p.is_file()} == bound


def test_the_release_a_receipt_records_is_one_fact_on_each_surface_that_shows_it(world, monkeypatch):
    """Integration condition 5 (R14, 2026-12-21), claim (d), source identity: a build that names
    stored files (``--source``) records each role's release and its basis as its newest receipt
    holds them, and Sources (`sources_view.file_release`), the build form (`build_form
    .file_facts`), the build record's ``sources`` section and GET /api/v1/workspaces, for a
    request D8 allows and for one it does not (the section carries no server path, so both
    answers carry it whole), say the same release with the same basis for that file. The
    Workspaces details' Version cell of a kept file shows its declared version, not its release
    (D1.11 as built; recorded in the report, not pinned here)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes import lists
    from src.webui.components import build_form as bf
    from src.webui.components import sources_view as sv
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    done = _cli("--workspace", "fixture", "--sources-dir", world["sources"],
                *_by_source(world["digests"]), *BUDGET)
    assert done.returncode == 0, done.stderr[-3000:]
    section = json.loads((world["root"] / "fixture" / "workspace_build.json").read_text())["sources"]
    recorded = {role: (entry["receipts"][-1]["release"], entry["receipts"][-1]["release_basis"])
                for role, entry in section["roles"].items()}
    assert recorded == {"mondo": ("2026-11-03", "declared"), "hpo": ("2026-09-01", "declared"),
                        "phenotype_hpoa": ("2026-09-01", "declared"),
                        "genes_to_phenotype": (None, "none")}
    listed = sv.read_sources(operator=True)
    form = bf.fresh_files({})

    def said(facts):
        return facts["release"], facts["basis"]

    for role, digest in world["digests"].items():
        item = next(f for f in listed["files"] if (f["role"], f["sha256"]) == (role, digest))
        offered = next(f for f in form["source_files"] if (f["role"], f["sha256"]) == (role, digest))
        assert said(sv.file_release(role, item)) == said(bf.file_facts(role, offered)) == \
            recorded[role], role
    app = FastAPI()
    app.include_router(lists.router, prefix="/api/v1")
    operator_mode(monkeypatch)
    answers = [TestClient(app, base_url=OPERATOR_BASE_URL).get("/api/v1/workspaces").json(),
               TestClient(app).get("/api/v1/workspaces").json()]
    for answer in answers:
        [item] = [i for i in answer["workspaces"] if i["name"] == "fixture"]
        assert item["build"]["sources"] == section
    assert str(world["tmp"]) not in json.dumps(answers[1])


def test_the_recorded_hpo_trio_reads_an_asked_release_as_the_build_form_does(world):
    """**K01 part 2, fix round 1 (PI-2; BACKLOG 123, 2026-12-21)**: a file that declares no
    release (the gene file always) is known by the release a release Get asked for, which its
    receipt records (``requested``); the build that names it by ``--source`` reads that receipt,
    so the HPO trio it records says that release with that basis, as the build form's trio,
    Sources and the record's own receipt do: one value, one basis and one verdict for the same
    four files. The record reads back whole (its section is no problem), and the workspaces list
    carries it. At 50987eb9 the record's trio said the gene file's release was not known
    (``none``) and the verdict ``same``, while the form said "▲ The gene annotations were made
    with HPO 2026-08-01 (asked); the ontology is 2026-09-01"."""
    import hashlib

    from src.api.services import server_lists
    from src.kg import source_store
    from src.webui.components import build_form as bf

    digest = world["digests"]["genes_to_phenotype"]
    data = (FIXTURE / FILES["genes_to_phenotype"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    staged = world["sources"] / ".stage-genes"
    staged.write_bytes(data)
    source_store.publish(world["sources"], "genes_to_phenotype", staged, source_store.Receipt(
        role="genes_to_phenotype", sha256=digest, size_bytes=len(data),
        filename="genes_to_phenotype.txt", declared_version=None, verification="buildable",
        method="download", locator="https://purl.obolibrary.org/obo/hp/releases/2026-08-01/"
                                   "genes_to_phenotype.txt",
        resolved=(), counts={"rows": 21, "rows_with_hp_id": 21},
        acquired_at="2026-12-21T07:42:00Z", job_id="sources-20261221-074200-b8b8b8",
        release="2026-08-01", release_basis="requested", release_request="2026-08-01",
        product="genes_to_phenotype.txt", release_rule="release-of/1"))
    form = bf.fresh_files({})
    trio = _plain(bf.trio_html(dict(world["digests"]), form))
    assert ("The gene annotations were made with HPO 2026-08-01 (asked); the ontology is "
            "2026-09-01") in trio, trio
    done = _cli("--workspace", "fixture", "--sources-dir", world["sources"],
                *_by_source(world["digests"]), *BUDGET)
    assert done.returncode == 0, done.stderr[-3000:]
    [item] = [i for i in server_lists.list_workspaces().items if i.name == "fixture"]
    build = item.build
    assert build["state"] == "recorded" and build["sources"] is not None, build
    recorded = build["sources"]["hpo_trio"]
    assert recorded["genes_to_phenotype"] == {"release": "2026-08-01", "basis": "requested"}
    assert recorded["ontology"] == {"release": "2026-09-01", "basis": "declared"}
    assert recorded["verdict"] == "differs"
    receipts = build["sources"]["roles"]["genes_to_phenotype"]["receipts"]
    assert {(x["release"], x["release_basis"]) for x in receipts} == {
        (None, "none"), ("2026-08-01", "requested")}, "the server_file receipt and the asked one"


def _plain(markup: str) -> str:
    import re

    return " ".join(re.sub(r"<[^>]+>", " ", markup).split())


# ---------------------------------------------------------------------------
# K01 part 2, fix round 2 (P1-1, XL-4): the build's own read of an input refused
# ---------------------------------------------------------------------------
#: How the build's refusal names each role's file (`workspace_build._read_refused`).
READ_ROLE_WORDS = {"mondo": "MONDO ontology (mondo.obo)", "hpo": "HPO ontology (hp.obo)",
                   "phenotype_hpoa": "disease annotation file (phenotype.hpoa)",
                   "genes_to_phenotype": "gene annotation file (genes_to_phenotype.txt)"}


def _read_refused_words(role: str, name: str) -> str:
    from src.config.system_refusals import NEXT_STEP, words
    from tests.fixtures.refused_reads import CLASSES

    return (f"The {READ_ROLE_WORDS[role]} cannot be read ({words(CLASSES[name], 'read')}). "
            f"{NEXT_STEP[CLASSES[name]]} Nothing was written.")


@pytest.mark.parametrize("role", ROLES)
def test_a_build_whose_read_of_an_input_the_system_refuses_says_it_by_its_class(world, monkeypatch,
                                                                               caplog, role):
    """**K01 part 2, fix round 2 (P1-1, XL-4; BACKLOG 123, 2026-12-21)**: the build reads its four
    inputs at one place (`workspace_build._read_input`): an ontology where the loader opens it and
    duplicates its descriptor for pronto, after the identity scan read it; an annotation file where the
    parser reads it once. A read the system refuses there (a permission change, an I/O error, the
    open-file limit) is the build's refusal: the file named by its role, N3's class words and the
    administrator's step, "Nothing was written.", its reason the read's class
    (`source_store.READ_REFUSED`), the exception logged once and marked as said (`logger.SAID`), no
    staging left; never the system's text or the stored file's path. At ba21901c each raised the
    system's `OSError` out of the build (the probe's P1-1 for hp.obo and mondo.obo, the cross-layer
    step's XL-4 for phenotype.hpoa)."""
    import logging

    from src.config.system_refusals import cause_class
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import (
        BuildRefused,
        SourceInput,
        WorkspaceBuildRequest,
        build_workspace,
    )
    from tests.fixtures.refused_build_reads import MARKER, refuse_build_read

    stored = {r: world["sources"] / r / world["digests"][r] / FILES[r] for r in ROLES}
    caplog.set_level(logging.WARNING, logger="src.kg.workspace_build")
    for name in ("EACCES", "EIO", "EMFILE"):
        number = getattr(errno, name)
        caplog.clear()
        target = world["root"] / f"refused-{role.replace('_', '-')}-{name.lower()}"
        request = WorkspaceBuildRequest(
            target=target,
            sources={r: SourceInput(stored[r], world["digests"][r], named_by="store") for r in ROLES},
            feature_dim=64, samples=SampleBudget(num_train=200, num_val=50,
                                                 val_disease_fraction=0.2, seed=42))
        undo = refuse_build_read(role, number)
        try:
            with pytest.raises(BuildRefused) as refused:
                build_workspace(request, verify=verify_workspace)
        finally:
            undo()
        said = str(refused.value)
        assert said == _read_refused_words(role, name), said
        assert refused.value.reason == source_store.READ_REFUSED[cause_class(OSError(number, ""))]
        assert MARKER not in said and str(world["sources"]) not in said and "Errno" not in said
        assert not target.exists() and _hidden(world["root"]) == []
        logged = [rec for rec in caplog.records if rec.exc_info and MARKER in str(rec.exc_info[1])]
        assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
        from src.utils.logger import SAID

        assert getattr(logged[0], SAID, False) is True


#: A build by path flags: each role's file named by its own flag (copies of the fixture's files).
def _by_path(folder: Path) -> list:
    folder.mkdir(parents=True, exist_ok=True)
    flags = {"mondo": "--mondo-path", "hpo": "--hpo-path", "phenotype_hpoa": "--phenotype-hpoa-path",
             "genes_to_phenotype": "--genes-to-phenotype-path"}
    out = []
    for role in ROLES:
        shutil.copyfile(FIXTURE / FILES[role], folder / FILES[role])
        out += [flags[role], str(folder / FILES[role])]
    return out


def test_the_command_and_the_build_job_say_a_refused_input_read_by_its_class(world, monkeypatch,
                                                                             tmp_path, caplog):
    """**K01 part 2, fix round 2 (P1-1, XL-4; BACKLOG 123, 2026-12-21)**, at every exit: a build by
    ``--source`` whose hp.obo read the system refuses where the loader opens it, and one by path flags
    whose mondo.obo descriptor the open-file limit refuses, end the command with the refusal's words
    (exit 1, the build's refusal), the system's text only in the log's traceback, marked as said; a
    service build whose hp.obo read is refused fails with the same words as its record's last output,
    status and the build form's "Not built" line (its first sentence) and Why, never "An unexpected error" and never the
    system's text (the whole output, its traceback once, is the service log's). Nothing is published,
    no staging is left, and the same commands, restored, publish. At ba21901c each ended with Python's
    traceback, its last line "PermissionError: [Errno 13] <text>: '<path>'", and the job's record and
    the build form said "An unexpected error … Ref: PermissionError" (the probe's P1-1)."""
    import logging

    import src.api.services.training_manager as tm
    from src.api.services.workspace_builds import start_build
    from src.webui.components import build_form as bf
    from tests.fixtures import refused_build_reads as refusing

    def command(role, name, args):
        env = {**os.environ, "BUILD_TEST_REFUSE": json.dumps({"role": role,
                                                               "errno": getattr(errno, name)})}
        return subprocess.run([sys.executable, str(Path(refusing.__file__)), *args], cwd=str(REPO),
                              env=env, capture_output=True, text=True, timeout=600)

    by_source = ["--workspace", str(tmp_path / "cli" / "by-source"), "--sources-dir",
                 str(world["sources"]), *_by_source(world["digests"]), *BUDGET]
    by_path = ["--workspace", str(tmp_path / "cli" / "by-path"), *_by_path(tmp_path / "files"),
               *BUDGET]
    for role, name, args in (("hpo", "EACCES", by_source), ("mondo", "EMFILE", by_path)):
        done = command(role, name, args)
        assert done.returncode == 1, done.stderr[-3000:]
        lines = done.stderr.strip().splitlines()
        assert lines[-1] == _read_refused_words(role, name), lines[-1]
        from src.utils.logger import SAID_MARK

        assert [line for line in lines if refusing.MARKER in line
                and not line.startswith(SAID_MARK)] == [], "the system's text only in the log"
        assert "Traceback (most recent call last):" not in lines
        assert not (tmp_path / "cli").exists() or not any((tmp_path / "cli").iterdir())

    row = tm.JOB_TYPES["build"]
    monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
        row.name, row.noun, row.none_running, str(Path(refusing.__file__)), row.stopped_status,
        resource=row.resource))
    records = tmp_path / "job-records"
    world["manager"].open_records(records)
    monkeypatch.setenv("BUILD_TEST_REFUSE", json.dumps({"role": "hpo", "errno": errno.EIO}))
    caplog.set_level(logging.INFO, logger=tm.__name__)
    started = start_build(_form(world, name="refused-read"))
    assert started["success"], started
    status = _wait(world["manager"], started["job_id"])
    said = _read_refused_words("hpo", "EIO")
    assert (status["status"], status["exit_code"]) == ("failed", 1), status
    message = status["error_message"]
    assert message.splitlines()[-1] == said, message
    assert bf.build_reason(message) == said
    page = _plain(bf.ended_html(status))
    lead = said.split(". ")[0] + "."
    assert f"Not built: {lead} Nothing was published." in page and f"Why {said}" in page, page
    assert "unexpected" not in page.lower(), page
    kept = "".join(path.read_text(encoding="utf-8") for path in records.iterdir())
    shown = json.dumps(status, default=str) + page + kept + _log(world["manager"], started["job_id"])
    assert said in kept
    assert "An unexpected error" not in shown and refusing.MARKER not in shown and "Errno" not in shown
    assert status["progress"]["stage"] == "loading" and status["progress"]["role"] == "hpo"
    service_log = [rec.getMessage() for rec in caplog.records if started["job_id"] in rec.getMessage()]
    assert sum("Traceback (most recent call last):" in line for line in service_log) == 1
    assert any(refusing.MARKER in line for line in service_log), "the service log keeps the cause"
    assert not (world["root"] / "refused-read").exists() and _hidden(world["root"]) == []

    monkeypatch.delenv("BUILD_TEST_REFUSE")
    for args in (by_source, by_path):
        again = _cli(*args)
        assert again.returncode == 0, again.stderr[-3000:]
    assert sorted(p.name for p in (tmp_path / "cli").iterdir()) == ["by-path", "by-source"]
    assert [p.name for p in (tmp_path / "cli").iterdir() if p.name.startswith(".")] == []


def test_a_refusal_that_holds_of_an_ontologys_read_is_said_by_its_role_from_its_identity_scan(
        world, monkeypatch, tmp_path):
    """**K01 part 2, fix round 3 (the third probe's A; BACKLOG 123, 2026-12-21)**: an ontology file the
    system refuses to read for good (a permission change made before the build) is refused by the
    selection's identity scan, before the loader opens it, and that read is the build's own: a build by
    ``--source`` whose hp.obo, and one by path flags whose mondo.obo, the system refuses at every read end
    the command with the build's refusal by its class (exit 1, the file named by its role, the system's text
    only in the log's traceback, marked as said); a service build whose hp.obo is refused so fails with the
    same words in its record, status and the build form's "Not built" line. Nothing is published and no
    staging is left. At 5d72071d each ended "Ontology selection stopped the build:" with the file's server
    path ("a server path" on the page), exit 2; only a refusal starting after the scan (fix round 2's
    injection) got the role's words."""
    import html

    import src.api.services.training_manager as tm
    from src.api.services.workspace_builds import start_build
    from src.utils.logger import SAID_MARK
    from src.webui.components import build_form as bf
    from tests.fixtures import refused_build_reads as refusing

    def every(role):
        return json.dumps({"role": role, "errno": errno.EACCES, "every": True})

    by_source = ["--workspace", str(tmp_path / "cli" / "by-source"), "--sources-dir",
                 str(world["sources"]), *_by_source(world["digests"]), *BUDGET]
    by_path = ["--workspace", str(tmp_path / "cli" / "by-path"), *_by_path(tmp_path / "files"),
               *BUDGET]
    for role, args in (("hpo", by_source), ("mondo", by_path)):
        done = subprocess.run([sys.executable, str(Path(refusing.__file__)), *args], cwd=str(REPO),
                              env={**os.environ, "BUILD_TEST_REFUSE": every(role)},
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 1, done.stderr[-3000:]
        lines = done.stderr.strip().splitlines()
        assert lines[-1] == _read_refused_words(role, "EACCES"), lines[-3:]
        assert "Ontology selection stopped the build:" not in lines
        assert [line for line in lines if refusing.MARKER in line
                and not line.startswith(SAID_MARK)] == [], "the system's text only in the log"
        assert not (tmp_path / "cli").exists() or not any((tmp_path / "cli").iterdir())

    row = tm.JOB_TYPES["build"]
    monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
        row.name, row.noun, row.none_running, str(Path(refusing.__file__)), row.stopped_status,
        resource=row.resource))
    monkeypatch.setenv("BUILD_TEST_REFUSE", every("hpo"))
    started = start_build(_form(world, name="refused-scan"))
    assert started["success"], started
    status = _wait(world["manager"], started["job_id"])
    said = _read_refused_words("hpo", "EACCES")
    assert (status["status"], status["exit_code"]) == ("failed", 1), status
    assert status["error_message"].splitlines()[-1] == said, status["error_message"]
    page = html.unescape(_plain(bf.ended_html(status)))
    assert f"Not built: {said.split('. ')[0]}. Nothing was published." in page and f"Why {said}" in page
    shown = json.dumps(status, default=str) + page
    assert "Ontology selection" not in shown and "a server path" not in page, page
    assert refusing.MARKER not in shown and "Errno" not in shown and "unexpected" not in page.lower()
    assert not (world["root"] / "refused-scan").exists() and _hidden(world["root"]) == []
