"""
Test results in a package: gathered, staged, checked and published (lane Q2).
=============================================================================
`src/evaluation/package_results.py` (`docs/working/packages/SPEC.md` I.2.3,
I.3.3 to I.3.6, I.5's mark; the owner's decision 2 of 2026-12-02), and the one
writer it adds to the registry (`cohort_registry.publish_staged`). Pinned on a
registry planted with one supplied cohort (ranks), one KG edge set (scores)
and one generated split, each made by the registry's own writers where a
workspace can make it (the supplied and the generated, imported from the demo
workspace) and by hand where a trained model would be needed (the KG edge
set); its reports are built in memory as the measurement writes them, kept
in the version's store, and one is registered by `register_report`:

- `gather` finds exactly the carried checkpoints' kept reports; another
  checkpoint's report is never opened; a report whose block is not its
  version's, or (with a binding) one bound to another graph, stays
  ``unchecked``; a ledger record with no kept report stays ``not_kept``;
  ``registered`` follows the ledger, and an unreadable one says no; nothing
  but the allowed files is opened (I.7.2 item 5);
- `check_result` is the one check: the same bad report is refused by the
  export and the import alike;
- `stage` refuses, naming the member, a restamped ``cohort.json``, a
  ``samples.json`` the version's record does not bind, a report's block, a
  run not named for its checkpoint, an output digest, a version bound to
  another graph and a checkpoint the import neither adds nor finds;
- each conflict of I.3.4 gives its state, a store or run here that is a link
  is said by its cause, too little room in the registry adds nothing (the
  one case a result is not checked), and every other result is checked,
  added or not (the owner's decision 6, review Q2-R4);
- `commit`: no-replace renames, every run marked before its rename (one whose
  mark cannot be written is left out), the usage history's ``imported`` entry
  (a busy lock leaves the run published and says so), registration through
  `register_report` with ``environ`` left None and only of runs it added, a
  result already here keeping its state;
- `owned_staging` leaves no ``<registry>/.incoming`` on any way out.

The mark's reader and the store's scan are pinned in `test_report_store.py`.

Module: tests/unit/test_package_results.py
"""
from __future__ import annotations

import copy
import errno
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config.server_settings import ENV_REGISTRY
from src.evaluation import package_results as pr
from src.evaluation.cohort_registry import (
    KG_EDGES_TAKEN_FROM,
    KG_EDGES_WHAT_THIS_IS,
    KINDED_SCHEMA_VERSION,
    cohort_version_block,
    commit_import,
    encode_json,
    prepare_generated_import,
    publish_staged,
    resolve_version,
)
from src.evaluation.report_store import (
    IMPORTED_FILE,
    read_imported,
    read_usage_history,
    scan_report_store,
)
from src.evaluation.sidecar import LEDGER_FILENAME, find_run, read_ledger
from src.kg.package_format import Manifest, Member, PackageRefused
from tests.fixtures.opens import count_opens

A_BYTES = b"the weights of checkpoint A\n"
B_BYTES = b"the weights of checkpoint B\n"
A = hashlib.sha256(A_BYTES).hexdigest()
B = hashlib.sha256(B_BYTES).hexdigest()
SUPPLIED, KG, GENERATED = "demo-cohort", "kg-test", "gen-val"
PACKAGE = "demo-disease-20261202"
OTHER_GRAPH = {"kg": "1" * 64, "node_features": "2" * 64, "edge_indices": "3" * 64,
               "num_nodes": "4" * 64}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_id(digest: str, tail: str) -> str:
    return f"20261201T074400Z-{digest[:12]}-{tail}"


S_A, S_B, S_GONE = _run_id(A, "0000000a"), _run_id(B, "0000000b"), _run_id(A, "0000000c")
K_A, G_A = _run_id(A, "0000000d"), _run_id(A, "0000000e")


# =============================================================================
# The planted registry
# =============================================================================
def _plant_kg_edges(registry: Path, bound, record_sha256: str):
    """A KG edge set kept as `commit_import` keeps one (its manifest and
    ``pairs.bin``), for the demo workspace's graph: a real one needs a trained
    model's record (`prepare_kg_edges_import`), and nothing here reads its pairs
    but by their digest."""
    from tests.unit.test_ledger_by_data_kind import kg_edges_block

    pairs = bytes(range(192))
    block = kg_edges_block(graph=dict(bound), dataset_record_sha256=record_sha256)
    block["pairs"]["sha256"] = _sha(pairs)
    manifest = {
        "schema_version": KINDED_SCHEMA_VERSION, "kind": "kg_edges",
        "what_this_is": KG_EDGES_WHAT_THIS_IS, "label": KG, "role": "test",
        "graph": dict(bound), "dataset_record": {"sha256": record_sha256, "sources": []},
        **{key: copy.deepcopy(block[key]) for key in (
            "graph_view", "split", "message_passing", "pairs", "counts", "count_units")},
        "taken_from": {"checkpoint_sha256": "c" * 64, "record_fields": list(KG_EDGES_TAKEN_FROM)},
        "imported": {"at": "2026-11-30T12:00:00Z", "code_revision": {"state": "not_recorded"}},
    }
    directory = registry / "versions" / KG
    directory.mkdir(parents=True)
    (directory / "pairs.bin").write_bytes(pairs)
    (directory / "cohort.json").write_bytes(encode_json(manifest))
    return resolve_version(registry, KG)


def _report(version, checkpoint: str):
    """A report of `version` measured on `checkpoint`, as the measurement writes
    it for the version's kind (its block is the version's own)."""
    from tests.unit.test_evaluation_sidecar import registered_manifest, registered_report
    from tests.unit.test_ledger_by_data_kind import exposure_block, kg_edges_report

    block = cohort_version_block(version)
    digests = {**registered_manifest()["artifact_digests"], "checkpoint": checkpoint}
    if version.kind == "kg_edges":
        exposure = exposure_block()
        exposure["sources"]["model_record"]["checkpoint_sha256"] = checkpoint
        exposure["sources"]["version"]["manifest_sha256"] = block["manifest_sha256"]
        return kg_edges_report(cohort_version=block, artifact_digests=digests, exposure=exposure)
    if version.kind == "generated":
        return registered_report(None, 5, split=block["role"], cohort_kind="generated",
                                 n_samples=5, cohort_version=block, r10=None,
                                 artifact_digests=digests)
    return registered_report(cohort_version=block, split=block["role"], artifact_digests=digests)


def keep_report(version, checkpoint: str, run_id: str, report=None) -> Path:
    """`report` (by default `_report`'s) kept in run `run_id` of `version`'s store,
    with its output, as `measure_scorer` publishes them; returns ``report.json``."""
    report = copy.deepcopy(report if report is not None else _report(version, checkpoint))
    run_dir = version.directory / "reports" / run_id
    run_dir.mkdir(parents=True)
    if version.kind == "kg_edges":
        data = f"scores of {run_id}\n".encode()
        (run_dir / "scores.bin").write_bytes(data)
        report["scores"] = {"file": "scores.bin", "sha256": _sha(data), "rows": 6,
                            "bytes": len(data)}
    else:
        data = encode_json({"ranks": [1, 2, 3], "run": run_id})
        (run_dir / "ranks.json").write_bytes(data)
        report["ranks"] = {"file": "ranks.json", "sha256": _sha(data)}
    (run_dir / "report.json").write_bytes(encode_json(report))
    return run_dir / "report.json"


def _register(report: Path, checkpoint: Path, registry: Path) -> None:
    from src.evaluation.registration import register_report

    register_report(report, checkpoint=checkpoint, environ={ENV_REGISTRY: str(registry)})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Server A, built once: the demo workspace, its registry with the three
    versions and their runs, checkpoints A and B and the ledger beside them."""
    from src.evaluation.workspace_check import verify_workspace
    from tests.fixtures.registered_cohort import (
        IMPORTED_AT,
        graph_source_cases,
        import_version,
        write_demo_workspace,
        write_source,
    )

    root = tmp_path_factory.mktemp("package_results")
    workspace = write_demo_workspace(root / "workspace")
    bound, _cohorts, _digests, record = verify_workspace(workspace)
    server = root / "a"
    registry = server / "registry"
    registry.mkdir(parents=True)
    supplied = import_version(registry, workspace, write_source(
        root / "cases.json", graph_source_cases(workspace)), label=SUPPLIED, role="demo")
    plan = prepare_generated_import(registry, workspace, GENERATED, "val")
    generated = commit_import(plan, registry, plan.preview_id, now=IMPORTED_AT)
    kg = _plant_kg_edges(registry, bound, record.identity.sha256)
    checkpoints = server / "runs" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "a.pt").write_bytes(A_BYTES)
    (checkpoints / "b.pt").write_bytes(B_BYTES)

    kept = keep_report(supplied, A, S_A)
    keep_report(supplied, B, S_B)
    gone = keep_report(supplied, A, S_GONE)
    keep_report(kg, A, K_A)
    keep_report(generated, A, G_A)
    _register(kept, checkpoints / "a.pt", registry)
    _register(gone, checkpoints / "a.pt", registry)
    shutil.rmtree(gone.parent)
    return SimpleNamespace(root=server, bound=dict(bound), record=record.identity.sha256)


@pytest.fixture
def world(built, tmp_path):
    """A copy of server A for one test: its registry and checkpoints."""
    root = tmp_path / "a"
    shutil.copytree(built.root, root, symlinks=True)
    registry = root / "registry"
    return SimpleNamespace(
        root=root, registry=registry, bound=built.bound, record=built.record,
        a=root / "runs" / "checkpoints" / "a.pt", b=root / "runs" / "checkpoints" / "b.pt",
        binding=(built.bound, built.record),
        version=lambda label: resolve_version(registry, label),
        run=lambda label, run_id: registry / "versions" / label / "reports" / run_id)


# =============================================================================
# Export: gather
# =============================================================================
def _paths(label: str, files) -> set:
    return {f"results/{label}/{name}" for name in files}


def test_gather_finds_exactly_the_carried_checkpoints_kept_reports(world):
    """The three versions travel with A's one report each, their own files
    and each report's output; B's run is not A's; the registered report is
    said so by the ledger beside A, the others not; and the ledger's record
    of a run the registry no longer keeps stays ``not_kept``."""
    gathered = pr.gather(world.registry, {A: world.a}, binding=world.binding)

    results = gathered.results
    assert [(v.label, v.kind) for v in results.versions] == [
        (SUPPLIED, "supplied"), (GENERATED, "generated"), (KG, "kg_edges")]
    for version in results.versions:
        assert version.manifest_sha256 == world.version(version.label).identity.sha256
    assert [(r.label, r.run_id, r.checkpoint_sha256, r.registered) for r in results.reports] == [
        (SUPPLIED, S_A, A, True), (GENERATED, G_A, A, False), (KG, K_A, A, False)]
    for report in results.reports:
        path = world.run(report.label, report.run_id) / "report.json"
        assert report.report_sha256 == _sha(path.read_bytes())
    assert {copy.path for copy in gathered.copies} == (
        _paths(SUPPLIED, ("cohort.json", "samples.json", f"{S_A}/report.json",
                          f"{S_A}/ranks.json"))
        | _paths(GENERATED, ("cohort.json", "samples.json", "split_manifest.json",
                             f"{G_A}/report.json", f"{G_A}/ranks.json"))
        | _paths(KG, ("cohort.json", "pairs.bin", f"{K_A}/report.json", f"{K_A}/scores.bin")))
    assert [copy.path for copy in gathered.copies] == sorted(c.path for c in gathered.copies)
    for copied in gathered.copies:
        data = copied.source.read_bytes()
        assert (copied.size, copied.sha256) == (len(data), _sha(data)), copied.path
        assert copied.within == world.registry.resolve()
        assert copied.checkpoint_sha256 == (A if copied.path.count("/") == 3 else None)
    assert gathered.staying == {"unchecked": 0, "not_kept": 1}
    sizes = {c.path: c.size for c in gathered.copies}
    assert gathered.bytes_by_checkpoint == {A: sum(
        size for path, size in sizes.items() if path.count("/") == 3)}
    assert gathered.version_bytes == {label: sum(
        size for path, size in sizes.items()
        if path.startswith(f"results/{label}/") and path.count("/") == 2)
        for label in (SUPPLIED, GENERATED, KG)}


def test_another_checkpoints_report_and_the_stores_own_files_are_never_opened(world):
    """I.7.2 item 5: only each version's ``cohort.json``, the runs named for a
    carried checkpoint, the files of the versions they were measured on and the
    ledger beside the carried checkpoint are opened. B's run, the usage history
    and its lock, the registry's ``sources/`` and the marks are not."""
    supplied = world.registry / "versions" / SUPPLIED
    (world.run(SUPPLIED, S_A) / IMPORTED_FILE).write_bytes(b"{}")
    (supplied / "reports" / "notes.jsonl").write_bytes(b"")
    assert (supplied / "reports" / "usage.jsonl").is_file()

    with count_opens() as opens:
        gathered = pr.gather(world.registry, {A: world.a})

    assert {r.run_id for r in gathered.results.reports} == {S_A, K_A, G_A}
    never = [world.run(SUPPLIED, S_B) / "report.json", world.run(SUPPLIED, S_B) / "ranks.json",
             world.run(SUPPLIED, S_A) / IMPORTED_FILE, supplied / "reports" / "usage.jsonl",
             supplied / "reports" / "usage.jsonl.lock", supplied / "reports" / "notes.jsonl",
             world.b.parent / f"{LEDGER_FILENAME}.lock"]
    never += [path for path in (world.registry / "sources").iterdir()]
    assert [str(path) for path in never if opens.opens(path)] == []
    assert opens.listed(world.registry / "sources") == 0
    assert opens.opens(world.run(SUPPLIED, S_A) / "report.json") == 1
    assert opens.opens(world.a.parent / LEDGER_FILENAME) == 1


def test_a_report_whose_block_is_not_its_versions_stays_unchecked(world):
    """A kept report of A under the supplied version recording other counts:
    `check_result`'s block check refuses it, so it stays ``unchecked`` and
    nothing of it travels."""
    other = _report(world.version(SUPPLIED), A)
    other["manifest"]["cohort_version"]["counts"]["n_excluded"] = 99
    keep_report(world.version(SUPPLIED), A, _run_id(A, "0000000f"), other)

    gathered = pr.gather(world.registry, {A: world.a})

    assert gathered.staying == {"unchecked": 1, "not_kept": 1}
    assert {r.run_id for r in gathered.results.reports} == {S_A, K_A, G_A}
    assert not [c for c in gathered.copies if "0000000f" in c.path]


def test_an_interrupted_run_is_passed_over_and_a_linked_report_stays(world):
    """A run directory of A holding no ``report.json`` (an interrupted run) is
    passed over, as the store's scan passes it, and counts for nothing; a
    ``report.json`` that is a link is not one the store keeps, so it stays
    ``unchecked`` and the file it reaches is never opened."""
    interrupted = world.run(SUPPLIED, _run_id(A, "00000010"))
    interrupted.mkdir()
    (interrupted / "ranks.json").write_bytes(b"[]")
    linked = world.run(KG, K_A) / "report.json"
    elsewhere = world.root / "elsewhere.json"
    linked.rename(elsewhere)
    linked.symlink_to(elsewhere)

    with count_opens() as opens:
        gathered = pr.gather(world.registry, {A: world.a})

    assert gathered.staying == {"unchecked": 1, "not_kept": 1}
    assert {r.run_id for r in gathered.results.reports} == {S_A, G_A}
    assert opens.opens(elsewhere) == 0 and opens.opens(interrupted / "ranks.json") == 0


def test_with_a_binding_a_result_bound_to_another_graph_stays(world):
    """The child passes the exported workspace's binding: a version mapped
    against another graph would be refused at the target's binding check, so
    every report of it stays ``unchecked`` and nothing travels. Without a
    binding (the service's plan) the same reports travel."""
    gathered = pr.gather(world.registry, {A: world.a}, binding=(OTHER_GRAPH, world.record))
    assert gathered.results is None and gathered.copies == ()
    assert gathered.staying == {"unchecked": 3, "not_kept": 1}
    assert pr.gather(world.registry, {A: world.a}).staying == {"unchecked": 0, "not_kept": 1}


def test_a_version_whose_own_files_do_not_verify_stays_with_its_reports(world):
    """`kept_contents` must read verified: a version's ``samples.json`` changed
    after its import keeps its reports home (``unchecked``)."""
    samples = world.registry / "versions" / SUPPLIED / "samples.json"
    samples.write_bytes(samples.read_bytes() + b" ")

    gathered = pr.gather(world.registry, {A: world.a})

    assert gathered.staying["unchecked"] == 1
    assert {r.label for r in gathered.results.reports} == {GENERATED, KG}


def test_registered_follows_the_ledger_and_an_unreadable_ledger_says_no(world):
    """``registered`` is true only when the ledger beside the checkpoint holds
    a record of that run, version and checkpoint with the report's digest
    (`find_run`): a ledger that cannot be read says no for every report."""
    ledger = world.a.parent / LEDGER_FILENAME
    held, _ = read_ledger(ledger)
    assert find_run(held, S_A, world.version(SUPPLIED).identity.sha256, A).record is not None

    ledger.write_bytes(b"not a ledger")
    gathered = pr.gather(world.registry, {A: world.a})

    assert [r.registered for r in gathered.results.reports] == [False, False, False]
    assert gathered.staying["not_kept"] == 0


def test_a_registered_run_whose_report_was_replaced_is_not_said_registered(world):
    """The ledger names the run with the bytes it registered: a report of the
    run replaced since (another valid report, the same block) is kept and
    checked, and not registered."""
    report = world.run(SUPPLIED, S_A) / "report.json"
    data = json.loads(report.read_bytes())
    data["n_ground_truth_absent"] = 1
    report.write_bytes(encode_json(data))

    gathered = pr.gather(world.registry, {A: world.a})
    assert [(r.run_id, r.registered) for r in gathered.results.reports][0] == (S_A, False)
    assert gathered.results.reports[0].report_sha256 == _sha(report.read_bytes())


def test_nothing_carried_gathers_nothing(world):
    gathered = pr.gather(world.registry, {"9" * 64: world.a})
    assert gathered.results is None and gathered.copies == ()
    assert gathered.staying == {"unchecked": 0, "not_kept": 0}


def test_a_version_name_a_drive_cannot_hold_refuses_the_export(world, monkeypatch):
    """I.2.5: a data version is never renamed, so a label a drive cannot hold
    refuses the export with the results, in the words said after
    "Not exported: "."""
    monkeypatch.setattr(pr, "package_name_problem",
                        lambda name: "a trailing dot" if name == KG else None)
    with pytest.raises(pr.ResultsRefused) as refused:
        pr.gather(world.registry, {A: world.a})
    assert refused.value.words == (f"the data version {KG} has a name a drive cannot hold, and "
                                   "a data version is never renamed. Leave out its test results.")


def test_a_report_or_a_version_file_over_its_cap_refuses_the_export(world, monkeypatch):
    """I.1.4, I.2.5: a report read whole is capped at `RESULT_RECORD_MAX_BYTES`,
    as is a version's ``cohort.json``; every other file at `MEMBER_MAX_BYTES`.
    One over its cap refuses the export, by name."""
    monkeypatch.setattr(pr, "RESULT_RECORD_MAX_BYTES", 10)
    with pytest.raises(pr.ResultsRefused) as refused:
        pr.gather(world.registry, {A: world.a})
    assert refused.value.words == f"the report of run {S_A} is larger than a package takes."
    monkeypatch.undo()
    outputs = max(c.size for c in pr.gather(world.registry, {A: world.a}).copies
                  if c.path.endswith((".bin", "ranks.json")) and c.path.count("/") == 3)
    monkeypatch.setattr(pr, "MEMBER_MAX_BYTES", outputs)
    with pytest.raises(pr.ResultsRefused) as refused:
        pr.gather(world.registry, {A: world.a})
    assert refused.value.words == (f"the data version {SUPPLIED} holds a file larger than a "
                                   "package takes.")
    monkeypatch.setattr(pr, "MEMBER_MAX_BYTES", outputs - 1)
    with pytest.raises(pr.ResultsRefused) as refused:
        pr.gather(world.registry, {A: world.a})
    assert refused.value.words.startswith("the report of run ")


# =============================================================================
# The package and the import's target
# =============================================================================
def _package(world, root: Path, gathered=None):
    """The package an export writes of `gathered` (by default all of A's
    results): its ``results/`` members copied at their package paths, and a
    record holding them. The record is a `Manifest` as `read_manifest` would
    return one for these members; the rest of a model package is the import
    job's (lane Q3) and is not read here."""
    gathered = gathered or pr.gather(world.registry, {A: world.a}, binding=world.binding)
    for copied in gathered.copies:
        target = root / copied.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(copied.source, target)
    members = tuple(Member(c.path, c.size, c.sha256) for c in gathered.copies)
    manifest = Manifest(
        created_at="2026-12-02T08:00:00Z", contents="model", revision="ab" * 20, dirty=False,
        exporter_job_id="package_export-20261202-080000-ab12", workspace_name="demo",
        fingerprint="f" * 64, gene_fixture=False, built_at=None, model=None, runs=(),
        sources=(), members=members, lineage=(), results=gathered.results, sha256="9" * 64)
    return manifest


def restamp(root: Path, manifest: Manifest, path: str, data: bytes) -> Manifest:
    """`manifest` with member `path` rewritten to `data` and listed so: its size
    and digest, and the digest its version or report names in ``results``."""
    (root / path).write_bytes(data)
    old = next(m for m in manifest.members if m.path == path)
    members = tuple(Member(path, len(data), _sha(data)) if m is old else m
                    for m in manifest.members)
    results = manifest.results
    parts = path.split("/")
    if parts[-1] == "cohort.json":
        results = replace(results, versions=tuple(
            replace(v, manifest_sha256=_sha(data)) if v.label == parts[1] else v
            for v in results.versions))
    if parts[-1] == "report.json":
        results = replace(results, reports=tuple(
            replace(r, report_sha256=_sha(data)) if (r.label, r.run_id) == tuple(parts[1:3])
            else r for r in results.reports))
    return replace(manifest, members=members, results=results)


@pytest.fixture
def target(tmp_path, monkeypatch):
    """Server B: an empty registry (the deployment's), and its own copy of
    checkpoint A."""
    registry = tmp_path / "b" / "registry"
    registry.mkdir(parents=True)
    checkpoint = tmp_path / "b" / "runs" / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(A_BYTES)
    monkeypatch.setenv(ENV_REGISTRY, str(registry))
    return SimpleNamespace(registry=registry, checkpoint=checkpoint)


def _stage(world, target, manifest: Manifest, package: Path, staging: Path, *, bound=None,
           checkpoints=(A,)):
    return pr.stage(manifest, package, staging, target.registry,
                    bound=bound or world.bound, dataset_record_sha256=world.record,
                    checkpoints=checkpoints, device_ok=lambda: True, advance=lambda n: None)


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


# =============================================================================
# check_result: the one check
# =============================================================================
def test_check_result_is_the_one_check_the_export_and_the_import_make(world, target,
                                                                     tmp_path, monkeypatch):
    """One report whose ranks are not the ones it names: the export's `gather`
    leaves it home and the import's `stage` refuses it, each through
    `check_result`, with the same reader's words."""
    calls = []
    real = pr.check_result

    def spy(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        except pr.ResultsRefused as exc:
            calls.append(exc.words)
            raise

    package = tmp_path / "package"
    manifest = _package(world, package)
    ranks = world.run(SUPPLIED, S_A) / "ranks.json"
    ranks.write_bytes(b"[]")
    monkeypatch.setattr(pr, "check_result", spy)

    assert pr.gather(world.registry, {A: world.a}).staying["unchecked"] == 1
    manifest = restamp(package, manifest, f"results/{SUPPLIED}/{S_A}/ranks.json", b"[]")
    with pr.owned_staging(target.registry, "job-1") as staging, \
            pytest.raises(pr.ResultsRefused) as refused:
        _stage(world, target, manifest, package, staging)

    said = "its ranks.json is not the file it names: its checksum (SHA-256) differs"
    assert calls == [said, said]
    assert refused.value.words == (f"the package's test results do not pass their own checks: "
                                   f"results/{SUPPLIED}/{S_A}/report.json: {said}.")


# =============================================================================
# stage: the checks, each naming its member
# =============================================================================
def _refused_at(world, target, manifest, package, **kwargs) -> str:
    before = _tree(target.registry)
    with pr.owned_staging(target.registry, "job-1") as staging, \
            pytest.raises(pr.ResultsRefused) as refused:
        _stage(world, target, manifest, package, staging, **kwargs)
    assert _tree(target.registry) == before, "a refusal adds nothing"
    return refused.value.words


LEAD = "the package's test results do not pass their own checks: "


def test_a_restamped_cohort_json_is_refused_naming_it(world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{SUPPLIED}/cohort.json"
    record = json.loads((package / path).read_bytes())
    record["label"] = "another"
    manifest = restamp(package, manifest, path, encode_json(record))

    words = _refused_at(world, target, manifest, package)
    assert words.startswith(f"{LEAD}{path}: versions/{SUPPLIED}/cohort.json names the label "
                            "'another'")
    assert str(tmp_path) not in words


def test_a_file_the_versions_record_does_not_bind_is_refused_naming_it(world, target,
                                                                       tmp_path):
    """A KG edge set keeps no ``samples.json``: one listed beside it is refused
    (I.3.3 check 2), never published."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{KG}/samples.json"
    (package / path).write_bytes(b"[]")
    manifest = replace(manifest, members=tuple(sorted(
        (*manifest.members, Member(path, 2, _sha(b"[]"))), key=lambda m: m.path)))

    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: its data version's record does not bind it.")


def test_a_version_file_that_is_not_its_bytes_is_refused_naming_it(world, target, tmp_path):
    """A restamped ``pairs.bin`` matches its listing and not the digest its
    version binds (I.3.3 check 3, `kept_contents`)."""
    package = tmp_path / "package"
    manifest = restamp(package, _package(world, package), f"results/{KG}/pairs.bin", b"x")
    words = _refused_at(world, target, manifest, package)
    assert words.startswith(f"{LEAD}results/{KG}/pairs.bin: the version's pairs.bin holds ")


def test_a_reports_block_is_refused_naming_the_report(world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{GENERATED}/{G_A}/report.json"
    report = json.loads((package / path).read_bytes())
    report["manifest"]["cohort_version"]["counts"]["samples"] = 6
    manifest = restamp(package, manifest, path, encode_json(report))

    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: it records another data version than the one it is kept under, "
        "differing in: counts.")


def test_a_run_not_named_for_its_checkpoint_is_refused(world, target, tmp_path):
    """The run of A's KG report moved under a name of B's digest."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    moved = _run_id(B, "0000000d")
    (package / "results" / KG / K_A).rename(package / "results" / KG / moved)
    manifest = replace(
        manifest,
        members=tuple(sorted((replace(m, path=m.path.replace(K_A, moved))
                              for m in manifest.members), key=lambda m: m.path)),
        results=replace(manifest.results, reports=tuple(
            replace(r, run_id=moved) if r.run_id == K_A else r
            for r in manifest.results.reports)))

    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}results/{KG}/{moved}/report.json: its run is not named for the checkpoint it "
        "measured.")


def test_an_output_whose_digest_is_not_the_reports_is_refused(world, target, tmp_path):
    package = tmp_path / "package"
    manifest = restamp(package, _package(world, package),
                       f"results/{KG}/{K_A}/scores.bin", b"other scores")
    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}results/{KG}/{K_A}/report.json: its scores.bin is not the file it names: its "
        "checksum (SHA-256) differs.")


def test_a_report_listed_for_another_checkpoint_than_it_measured_is_refused(world, target,
                                                                          tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    manifest = replace(manifest, results=replace(manifest.results, reports=tuple(
        replace(r, checkpoint_sha256=A[:12] + B[12:]) if r.run_id == K_A else r
        for r in manifest.results.reports)))
    assert _refused_at(world, target, manifest, package, checkpoints=(A, A[:12] + B[12:])) == (
        f"{LEAD}results/{KG}/{K_A}/report.json: it measured another checkpoint than the one it "
        "is listed for.")


def test_a_report_that_is_not_the_bytes_the_record_names_is_refused(world, target,
                                                                    tmp_path):
    """`check_result` reads the report against the digest the record names for
    it, before its bytes are decoded: bytes listed as the member but not named
    so are refused."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{SUPPLIED}/{S_A}/report.json"
    report = json.loads((package / path).read_bytes())
    report["n_ground_truth_absent"] = 1
    named = manifest.results
    manifest = replace(restamp(package, manifest, path, encode_json(report)), results=named)
    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: its checksum (SHA-256) differs.")


def test_a_report_naming_two_outputs_is_refused(world, target, tmp_path):
    """A report names exactly one kept output, ``ranks`` or ``scores``
    (measure_scorer.py:1540-1548)."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{SUPPLIED}/{S_A}/report.json"
    report = json.loads((package / path).read_bytes())
    report["scores"] = {"file": "scores.bin", "sha256": "f" * 64}
    manifest = restamp(package, manifest, path, encode_json(report))
    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: it does not name exactly one kept output (ranks or scores).")


def test_a_file_the_versions_record_binds_and_the_package_does_not_list_is_refused(
        world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{GENERATED}/split_manifest.json"
    manifest = replace(manifest, members=tuple(m for m in manifest.members if m.path != path))
    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: its data version's record binds it, and the package does not list it.")


def test_a_cohort_json_that_is_not_the_version_the_record_names_is_refused(world, target,
                                                                         tmp_path):
    """The record names each version by its ``cohort.json`` digest, which
    `resolve_version` compares before it decodes (I.3.3 check 1): another valid
    version's bytes, listed so but not named so, are refused there."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{SUPPLIED}/cohort.json"
    record = json.loads((package / path).read_bytes())
    record["imported"]["at"] = "2026-12-01T00:00:00Z"
    named = manifest.results
    manifest = replace(restamp(package, manifest, path, encode_json(record)), results=named)
    assert _refused_at(world, target, manifest, package) == (
        f"{LEAD}{path}: its checksum (SHA-256) differs.")


def test_a_version_bound_to_another_graph_is_refused(world, target, tmp_path):
    """The import checks the results against the workspace it goes into
    (I.3.3 check 4): measured on another graph, they are refused."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    words = _refused_at(world, target, manifest, package, bound=OTHER_GRAPH)
    assert words.startswith(f"{LEAD}results/{SUPPLIED}/{S_A}/report.json: its data version was "
                            "mapped against another graph than the workspace's (kg, ")


def test_a_report_of_a_checkpoint_this_import_neither_adds_nor_finds_is_refused(
        world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    assert _refused_at(world, target, manifest, package, checkpoints=()) == (
        f"{LEAD}results/{SUPPLIED}/{S_A}/report.json: it measured a checkpoint this import "
        "neither adds nor finds here.")


def test_a_member_not_the_listed_bytes_is_refused_by_the_copy(world, target, tmp_path):
    """Each member is copied against its listed digest (`copy_member`): the
    package's refusal, for the job to word."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    samples = package / f"results/{SUPPLIED}/samples.json"
    data = bytearray(samples.read_bytes())
    data[-2] ^= 1
    samples.write_bytes(bytes(data))
    with pr.owned_staging(target.registry, "job-1") as staging, \
            pytest.raises(PackageRefused) as refused:
        _stage(world, target, manifest, package, staging)
    assert refused.value.state == "differs"
    assert refused.value.words == (f"results/{SUPPLIED}/samples.json does not match the "
                                   "package: its checksum (SHA-256) differs")


def test_a_drive_gone_before_a_member_is_said_by_its_errno(world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    with pr.owned_staging(target.registry, "job-1") as staging, \
            pytest.raises(OSError) as gone:
        pr.stage(manifest, package, staging, target.registry, bound=world.bound,
                 dataset_record_sha256=world.record, checkpoints=(A,),
                 device_ok=lambda: False, advance=lambda n: None)
    assert gone.value.errno == errno.ENODEV


# =============================================================================
# Conflicts with the registry (I.3.4), the preview and the room
# =============================================================================
def _preview(manifest, registry):
    return pr.preview(registry, manifest.results, {m.path: m for m in manifest.members})


def test_into_an_empty_registry_every_version_is_added_with_its_runs(world, target, tmp_path):
    package = tmp_path / "package"
    manifest = _package(world, package)
    seen = _preview(manifest, target.registry)
    assert seen.versions == ((SUPPLIED, "to_add"), (GENERATED, "to_add"), (KG, "to_add"))
    assert seen.states == ((SUPPLIED, S_A, "to_add"), (GENERATED, G_A, "to_add"),
                           (KG, K_A, "to_add"))
    assert seen.causes == {}
    assert seen.need_bytes == sum(m.size for m in manifest.members)
    assert isinstance(seen.free_bytes, int) and seen.free_bytes > 0


def test_each_conflict_with_the_registry_gives_its_state(world, target, tmp_path):
    """I.3.4, one row each: the same version here (verified), with one run the
    same, one absent and one of other bytes; the same version here whose
    files do not verify; another version of the label; a folder without
    ``cohort.json``."""
    package = tmp_path / "package"
    gathered = pr.gather(world.registry, {A: world.a, B: world.b}, binding=world.binding)
    manifest = _package(world, package, gathered)
    here = target.registry / "versions"
    shutil.copytree(world.registry / "versions", here)
    shutil.rmtree(here / SUPPLIED / "reports" / S_B)                   # absent: to add
    (here / KG / "reports" / K_A / "scores.bin").write_bytes(b"x")     # other bytes
    samples = here / GENERATED / "samples.json"                        # not verified
    samples.write_bytes(samples.read_bytes() + b" ")

    seen = _preview(manifest, target.registry)
    assert seen.versions == ((SUPPLIED, "here"), (GENERATED, "not_added"), (KG, "here"))
    assert seen.states == ((SUPPLIED, S_A, "already_here"), (SUPPLIED, S_B, "to_add"),
                           (GENERATED, G_A, "not_added"), (KG, K_A, "not_added"))
    assert seen.causes == {
        GENERATED: f"{GENERATED}: the data version here does not pass its own checks.",
        f"{KG}/{K_A}": f"{KG}/{K_A}: another run of this id is here."}
    # Every result is staged and checked, added or not (review Q2-R4, lane Q3).
    assert seen.need_bytes == sum(m.size for m in manifest.members)

    shutil.rmtree(here / KG)
    (here / KG).mkdir()                                                # no cohort.json
    shutil.rmtree(here / GENERATED)
    shutil.copytree(world.registry / "versions" / SUPPLIED, here / GENERATED)  # other data
    seen = _preview(manifest, target.registry)
    assert seen.versions == ((SUPPLIED, "here"), (GENERATED, "not_added"), (KG, "not_added"))
    assert seen.causes == {
        GENERATED: f"{GENERATED}: a data version of this name here holds other data.",
        KG: f"{KG}: a data version of this name here holds other data."}


def test_another_valid_version_of_the_label_and_a_report_of_other_bytes_are_not_added(
        world, target, tmp_path):
    """A version of the label imported again here (another ``imported.at``, so
    another ``cohort.json`` digest) holds other data; a run of the id here whose
    report is other bytes is another run, whatever its output."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    here = target.registry / "versions"
    shutil.copytree(world.registry / "versions", here)
    record = json.loads((here / GENERATED / "cohort.json").read_bytes())
    record["imported"]["at"] = "2026-12-01T00:00:00Z"
    (here / GENERATED / "cohort.json").write_bytes(encode_json(record))
    assert resolve_version(target.registry, GENERATED).manifest["label"] == GENERATED
    report = here / SUPPLIED / "reports" / S_A / "report.json"
    report.write_bytes(report.read_bytes() + b"\n")

    seen = _preview(manifest, target.registry)
    assert seen.versions == ((SUPPLIED, "here"), (GENERATED, "not_added"), (KG, "here"))
    assert seen.states == ((SUPPLIED, S_A, "not_added"), (GENERATED, G_A, "not_added"),
                           (KG, K_A, "already_here"))
    assert seen.causes == {
        GENERATED: f"{GENERATED}: a data version of this name here holds other data.",
        f"{SUPPLIED}/{S_A}": f"{SUPPLIED}/{S_A}: another run of this id is here."}


def test_a_version_here_whose_store_or_run_cannot_be_used_is_said_so(world, target, tmp_path):
    """A version here whose ``reports/`` is a link out of the registry takes no
    run, said as its store that cannot be used; a run of the id here that is a
    link out of its store, or whose output is a link, as a run that cannot be
    read. None is "another run of this id" (review Q2-R5): the next step is to
    replace the link."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    here = target.registry / "versions"
    shutil.copytree(world.registry / "versions", here)
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.rmtree(here / KG / "reports")
    (here / KG / "reports").symlink_to(outside)
    run = here / GENERATED / "reports" / G_A
    run.rename(tmp_path / "moved")
    run.symlink_to(tmp_path / "moved")
    ranks = here / SUPPLIED / "reports" / S_A / "ranks.json"
    ranks.rename(ranks.with_name("kept.json"))
    ranks.symlink_to("kept.json")

    with count_opens() as opens:
        seen = _preview(manifest, target.registry)
    assert opens.opens(tmp_path / "moved" / "report.json") == 0, "read through the link"
    assert seen.versions == ((SUPPLIED, "here"), (GENERATED, "here"), (KG, "here"))
    assert set(seen.states) == {(SUPPLIED, S_A, "not_added"), (GENERATED, G_A, "not_added"),
                                (KG, K_A, "not_added")}
    assert sorted(seen.causes) == [f"{SUPPLIED}/{S_A}", f"{GENERATED}/{G_A}", f"{KG}/{K_A}"]
    assert seen.causes[f"{KG}/{K_A}"].startswith(
        f"{KG}: its report store here cannot be used (")
    assert seen.causes[f"{GENERATED}/{G_A}"].startswith(
        f"{GENERATED}/{G_A}: the run of this id here cannot be read (")
    assert seen.causes[f"{SUPPLIED}/{S_A}"] == (
        f"{SUPPLIED}/{S_A}: the run of this id here cannot be read (ranks.json is a link).")
    assert not [words for words in seen.causes.values() if "another run" in words]
    assert list(outside.iterdir()) == []


def test_stage_judges_as_the_preview_does_and_checks_every_result_it_carries(world, target,
                                                                             tmp_path):
    """Each result is copied into the staging and checked there, whether it is
    added, here already or one the registry cannot keep (the owner's decision
    6; review Q2-R4, lane Q3, 2026-12-02)."""
    package = tmp_path / "package"
    gathered = pr.gather(world.registry, {A: world.a, B: world.b}, binding=world.binding)
    manifest = _package(world, package, gathered)
    shutil.copytree(world.registry / "versions", target.registry / "versions")
    shutil.rmtree(target.registry / "versions" / SUPPLIED / "reports" / S_B)
    shutil.rmtree(target.registry / "versions" / KG)

    with pr.owned_staging(target.registry, "job-1") as staging:
        staged = _stage(world, target, manifest, package, staging, checkpoints=(A, B))
        assert staged.versions == {SUPPLIED: "here", GENERATED: "here", KG: "add"}
        assert staged.runs == {(SUPPLIED, S_A): "already_here", (SUPPLIED, S_B): "to_add",
                               (GENERATED, G_A): "already_here", (KG, K_A): "to_add"}
        assert sorted(str(p.relative_to(staging)) for p in staging.rglob("*") if p.is_file()) \
            == sorted(pr._staged_path(m.path) for m in manifest.members)


def test_too_little_room_in_the_registry_adds_nothing_and_copies_nothing(world, target,
                                                                         tmp_path, monkeypatch):
    package = tmp_path / "package"
    manifest = _package(world, package)
    monkeypatch.setattr(pr, "_free_bytes", lambda root: 400_000_000)
    with pr.owned_staging(target.registry, "job-1") as staging:
        staged = _stage(world, target, manifest, package, staging)
        assert list(staging.iterdir()) == []
    need = sum(m.size for m in manifest.members) + 10 ** 9
    from src.utils.file_modes import size_words

    words = f"needs {size_words(need)} free in the results registry, 400 MB is free."
    assert set(staged.runs.values()) == {"not_added"}
    assert set(staged.versions.values()) == {"not_added"}
    assert staged.why == {SUPPLIED: words, GENERATED: words, KG: words}


def test_every_result_is_checked_whether_it_is_added_or_not(world, target, tmp_path,
                                                            monkeypatch):
    """The owner's decision 6 ("if there is a problem, this import fails";
    review Q2-R4, decided for lane Q3, 2026-12-02): a KG report changed and
    restamped in the record fails the import when it would be added, when its
    label holds other data here, and when the same version and run are here
    already. Only a registry without room for the check leaves it not added,
    unread, and the import goes on (I.3.5)."""
    package = tmp_path / "package"
    manifest = _package(world, package)
    path = f"results/{KG}/{K_A}/report.json"
    report = json.loads((package / path).read_bytes())
    report["manifest"]["cohort_version"]["label"] = "another"
    manifest = restamp(package, manifest, path, encode_json(report))
    words = f"{LEAD}{path}: it records another data version than the one it is kept under"
    assert _refused_at(world, target, manifest, package).startswith(words)

    real = pr._free_bytes
    monkeypatch.setattr(pr, "_free_bytes", lambda root: 400_000_000)
    with pr.owned_staging(target.registry, "job-2") as staging:
        short = _stage(world, target, manifest, package, staging)
    monkeypatch.setattr(pr, "_free_bytes", real)
    assert short.runs[(KG, K_A)] == "not_added" and short.why[KG].startswith("needs ")

    (target.registry / "versions" / KG).mkdir(parents=True)
    assert _refused_at(world, target, manifest, package).startswith(words)
    shutil.rmtree(target.registry / "versions" / KG)
    shutil.copytree(world.registry / "versions" / KG, target.registry / "versions" / KG)
    shutil.copyfile(package / path, target.registry / "versions" / KG / "reports" / K_A
                    / "report.json")
    assert pr.preview(target.registry, manifest.results, {
        m.path: m for m in manifest.members}).states[-1] == (KG, K_A, "already_here")
    assert _refused_at(world, target, manifest, package).startswith(words)


# =============================================================================
# commit: publishing, in order
# =============================================================================
def _imported(world, target, tmp_path, manifest=None, package=None, files=None, *,
              prepare=None):
    package = package or tmp_path / "package"
    manifest = manifest or _package(world, package)
    with pr.owned_staging(target.registry, "job-1") as staging:
        staged = _stage(world, target, manifest, package, staging)
        if prepare is not None:
            prepare()
        rows = pr.commit(staged, target.registry, manifest, package=PACKAGE,
                         files=files if files is not None else {A: target.checkpoint})
    return manifest, rows


def test_an_import_publishes_each_run_marked_and_registers_what_the_exporter_had(
        world, target, tmp_path, monkeypatch):
    """Into an empty registry: each version renamed into place whole, each run
    marked before its rename (the mark names the package, its record and the
    report bytes), its ``imported`` usage entry kept, every file byte-identical;
    the one report the exporter registered is registered here through
    `register_report` beside B's checkpoint, with ``environ`` left None."""
    renames, registrations = [], []
    real_publish, real_register = pr.publish_staged, pr.register_report

    def publish(staging, registry, label, run_id=None):
        runs = (staging / "versions" / label / "reports").iterdir() if run_id is None else \
            [staging / "versions" / label / "reports" / run_id]
        renames.append((label, run_id, sorted((run / IMPORTED_FILE).is_file() for run in runs
                                              if run.is_dir())))
        return real_publish(staging, registry, label, run_id)

    def register(path, **kwargs):
        registrations.append((Path(path).parent.name, kwargs))
        return real_register(path, **kwargs)

    monkeypatch.setattr(pr, "publish_staged", publish)
    monkeypatch.setattr(pr, "register_report", register)
    manifest, rows = _imported(world, target, tmp_path)

    assert rows == ((SUPPLIED, S_A, "added", None), (GENERATED, G_A, "added", None),
                    (KG, K_A, "added", None))
    assert renames == [(SUPPLIED, None, [True]), (GENERATED, None, [True]), (KG, None, [True])]
    assert registrations == [(S_A, {"checkpoint": target.checkpoint})]
    for label, run_id in ((SUPPLIED, S_A), (GENERATED, G_A), (KG, K_A)):
        here = target.registry / "versions" / label / "reports" / run_id
        there = world.run(label, run_id)
        assert {p.name: p.read_bytes() for p in here.iterdir() if p.name != IMPORTED_FILE} == \
            {p.name: p.read_bytes() for p in there.iterdir()}
        mark, problem = read_imported(here, _sha((here / "report.json").read_bytes()))
        assert problem is None and mark["package"] == PACKAGE
        assert mark["manifest_sha256"] == manifest.sha256 and mark["revision"] == "ab" * 20
        entries, _ = read_usage_history(resolve_version(target.registry, label))
        assert [(e["kind"], e["run_id"], e["package"]) for e in entries
                if e["kind"] == "imported"] == [("imported", run_id, PACKAGE)]
    ledger, _ = read_ledger(target.checkpoint.parent / LEDGER_FILENAME)
    held = find_run(ledger, S_A, manifest.results.versions[0].manifest_sha256, A)
    assert held.record["source_artifact_digest"] == manifest.results.reports[0].report_sha256
    assert not (target.registry / ".incoming").exists()


def test_a_run_added_to_a_version_here_with_its_usage_lock_busy_stays_published(
        world, target, tmp_path, monkeypatch):
    """A version here, one run to add: renamed into its store with its mark;
    its usage history's lock held by another writer, it says the entry could
    not be written, and the run stays."""
    import src.evaluation.report_store as report_store
    from src.utils.file_lock import exclusive_lock

    monkeypatch.setattr(report_store, "APPEND_LOCK_GRACE_SECONDS", 0.1)
    package = tmp_path / "package"
    manifest = _package(world, package)
    shutil.copytree(world.registry / "versions" / GENERATED,
                    target.registry / "versions" / GENERATED)
    shutil.rmtree(target.registry / "versions" / GENERATED / "reports" / G_A)
    lock = target.registry / "versions" / GENERATED / "reports" / "usage.jsonl.lock"
    with exclusive_lock(lock, grace=0):
        _, rows = _imported(world, target, tmp_path, manifest, package)

    row = rows[1]
    assert row[:3] == (GENERATED, G_A, "added")
    assert row[3].startswith("added, its usage history entry could not be written: ")
    assert "is busy" in row[3]
    published = target.registry / "versions" / GENERATED / "reports" / G_A
    assert (published / IMPORTED_FILE).is_file() and (published / "report.json").is_file()


def test_nothing_is_replaced_a_version_that_appeared_meanwhile_is_judged_again(
        world, target, tmp_path):
    """Between the stage and the commit another version of the label
    appears: the rename meets it, which is kept as it was, and the results of
    the label are not added."""
    other = target.registry / "versions" / SUPPLIED

    def appear():
        """Another import of the label: the same data, another ``imported.at``."""
        shutil.copytree(world.registry / "versions" / SUPPLIED, other,
                        ignore=shutil.ignore_patterns("reports"))
        record = json.loads((other / "cohort.json").read_bytes())
        record["imported"]["at"] = "2026-12-01T00:00:00Z"
        (other / "cohort.json").write_bytes(encode_json(record))

    _, rows = _imported(world, target, tmp_path, prepare=appear)
    assert rows[0] == (SUPPLIED, S_A, "not_added",
                       f"{SUPPLIED}: a data version of this name here holds other data.")
    assert sorted(p.name for p in other.iterdir()) == ["cohort.json", "samples.json"]
    assert [row[2] for row in rows[1:]] == ["added", "added"]


def test_a_version_that_appeared_with_its_store_linked_out_takes_no_run(world, target,
                                                                       tmp_path):
    """Between the stage and the commit the KG version appears here, the same
    version, its ``reports/`` a link out of the registry: the rename of its run
    is refused when `publish_staged` resolves that store, and nothing lands
    outside the registry (review Q2-R2)."""
    outside = tmp_path / "outside"
    outside.mkdir()
    version = target.registry / "versions" / KG

    def appear():
        shutil.copytree(world.registry / "versions" / KG, version,
                        ignore=shutil.ignore_patterns("reports"))
        (version / "reports").symlink_to(outside)

    _, rows = _imported(world, target, tmp_path, prepare=appear)
    assert rows[2][:3] == (KG, K_A, "not_added")
    assert rows[2][3].startswith(f"{KG}: it could not be placed (")
    assert list(outside.iterdir()) == []


def test_a_mark_that_cannot_be_written_leaves_its_run_unpublished(world, target, tmp_path,
                                                                  monkeypatch):
    """Two carried checkpoints, so the supplied version to add holds two runs,
    and B's mark cannot be written (the disk full): B's run is not added, in
    its words, and is not renamed into place with its version, so every run
    the store's scan reads there holds its mark (review Q2-R1)."""
    real = pr.write_imported

    def failing(run_dir, **kwargs):
        if Path(run_dir).name == S_B:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(run_dir, **kwargs)

    monkeypatch.setattr(pr, "write_imported", failing)
    package = tmp_path / "package"
    manifest = _package(world, package, pr.gather(world.registry, {A: world.a, B: world.b},
                                                  binding=world.binding))
    with pr.owned_staging(target.registry, "job-1") as staging:
        staged = _stage(world, target, manifest, package, staging, checkpoints=(A, B))
        assert staged.versions[SUPPLIED] == "add"
        rows = pr.commit(staged, target.registry, manifest, package=PACKAGE,
                         files={A: target.checkpoint, B: target.checkpoint.with_name("b.pt")})

    by_run = {row[1]: row for row in rows}
    assert by_run[S_A][2] == "added"
    assert by_run[S_B] == (SUPPLIED, S_B, "not_added", f"{SUPPLIED}/{S_B}: its mark could not "
                                                       "be written (No space left on device).")
    version = resolve_version(target.registry, SUPPLIED)
    assert not (version.directory / "reports" / S_B).exists()
    scan = scan_report_store(version)
    assert set(scan.digests) == set(scan.imported) == {S_A}
    entries, _ = read_usage_history(version)
    assert [e["run_id"] for e in entries if e["kind"] == "imported"] == [S_A]


def test_a_version_here_that_stopped_verifying_meanwhile_takes_no_run(world, target,
                                                                     tmp_path):
    """Judged again at the rename: a version here whose files no longer verify
    takes no run, in its own words."""
    shutil.copytree(world.registry / "versions" / KG, target.registry / "versions" / KG)
    shutil.rmtree(target.registry / "versions" / KG / "reports" / K_A)
    pairs = target.registry / "versions" / KG / "pairs.bin"

    _, rows = _imported(world, target, tmp_path,
                        prepare=lambda: pairs.write_bytes(pairs.read_bytes() + b"x"))
    assert rows[2] == (KG, K_A, "not_added",
                       f"{KG}: the data version here does not pass its own checks.")
    assert not (target.registry / "versions" / KG / "reports" / K_A).exists()


def test_a_run_that_appeared_meanwhile_with_the_same_bytes_is_already_here(
        world, target, tmp_path):
    shutil.copytree(world.registry / "versions" / KG, target.registry / "versions" / KG)
    run = target.registry / "versions" / KG / "reports" / K_A
    shutil.rmtree(run)

    _, rows = _imported(world, target, tmp_path,
                        prepare=lambda: shutil.copytree(world.run(KG, K_A), run))
    assert rows[2] == (KG, K_A, "already_here", None)
    assert not (run / IMPORTED_FILE).exists(), "the run here is never replaced"


def test_a_run_that_appeared_meanwhile_as_a_link_is_said_as_one_that_cannot_be_read(
        world, target, tmp_path):
    """The rename meets a run of the id that appeared meanwhile, a link out of
    the store: judged again by `_run_here`, it is said by its cause, not as
    another run (review Q2-R5), and the link is never replaced."""
    shutil.copytree(world.registry / "versions" / KG, target.registry / "versions" / KG)
    run = target.registry / "versions" / KG / "reports" / K_A
    shutil.rmtree(run)
    elsewhere = tmp_path / "elsewhere"

    def appear():
        shutil.copytree(world.run(KG, K_A), elsewhere)
        run.symlink_to(elsewhere)

    _, rows = _imported(world, target, tmp_path, prepare=appear)
    assert rows[2][:3] == (KG, K_A, "not_added")
    assert rows[2][3].startswith(f"{KG}/{K_A}: the run of this id here cannot be read (")
    assert run.is_symlink() and not (elsewhere / IMPORTED_FILE).exists()


def test_a_result_already_here_keeps_its_registration_state_and_says_where_it_was(
        world, target, tmp_path, monkeypatch):
    """The exporter registered S_A; here it is already kept and not registered:
    it is not registered by the import (only runs it added are), and its row
    says it was registered on the other server."""
    calls = []
    monkeypatch.setattr(pr, "register_report", lambda *a, **k: calls.append(a))
    shutil.copytree(world.registry / "versions" / SUPPLIED,
                    target.registry / "versions" / SUPPLIED)

    _, rows = _imported(world, target, tmp_path)
    assert rows[0] == (SUPPLIED, S_A, "already_here", "registered on the other server, not here")
    assert calls == []
    assert not (target.checkpoint.parent / LEDGER_FILENAME).exists()


def test_a_registry_that_is_not_the_deployments_keeps_and_does_not_register(
        world, target, tmp_path, monkeypatch):
    """An import run by hand with another registry: `register_report`'s own
    deployment-registry check refuses, and the row says so; the run is kept."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv(ENV_REGISTRY, str(elsewhere))

    _, rows = _imported(world, target, tmp_path)
    assert rows[0] == (SUPPLIED, S_A, "added", "kept, not registered: not the deployment's "
                                               "registry")
    assert (target.registry / "versions" / SUPPLIED / "reports" / S_A / "report.json").is_file()


def test_a_busy_ledger_keeps_the_run_and_does_not_register_it(world, target, tmp_path,
                                                              monkeypatch):
    import src.evaluation.sidecar as sidecar
    from src.utils.file_lock import exclusive_lock

    monkeypatch.setattr(sidecar, "LEDGER_LOCK_GRACE_SECONDS", 0.1)
    lock = target.checkpoint.parent / f"{LEDGER_FILENAME}.lock"
    with exclusive_lock(lock, grace=0):
        _, rows = _imported(world, target, tmp_path)
    assert rows[0][:3] == (SUPPLIED, S_A, "added")
    assert rows[0][3].startswith("kept, not registered: ")
    assert "the ledger is busy" in rows[0][3]


def test_a_result_whose_model_is_not_here_is_not_added_nor_renamed_with_its_version(
        world, target, tmp_path):
    """A run whose checkpoint has no file here (`files`: its model was not
    added, a run of its name having appeared at the model's publish) is not
    added, in its words, and its staged copy is not renamed into place with
    the version it is in; a version none of whose runs is added is not
    renamed at all (I.3.3 check 5; review Q3-R6, lane Q3, 2026-12-02: each
    was added, "kept, not registered: its checkpoint is not on this
    server")."""
    package = tmp_path / "package"
    manifest = _package(world, package, pr.gather(world.registry, {A: world.a, B: world.b},
                                                  binding=world.binding))
    every = ((SUPPLIED, S_A), (SUPPLIED, S_B), (GENERATED, G_A), (KG, K_A))

    def committed(files):
        with pr.owned_staging(target.registry, "job-1") as staging:
            staged = _stage(world, target, manifest, package, staging, checkpoints=(A, B))
            return {row[1]: row for row in pr.commit(staged, target.registry, manifest,
                                                     package=PACKAGE, files=files)}

    rows = committed({})
    assert rows == {run_id: (label, run_id, "not_added", f"{label}/{run_id}: its model was "
                                                         "not added.")
                    for label, run_id in every}
    assert _tree(target.registry) == {}

    rows = committed({A: target.checkpoint})
    assert {run_id: row[2] for run_id, row in rows.items()} == {
        S_A: "added", S_B: "not_added", G_A: "added", K_A: "added"}
    assert rows[S_B][3] == f"{SUPPLIED}/{S_B}: its model was not added."
    version = resolve_version(target.registry, SUPPLIED)
    assert not (version.directory / "reports" / S_B).exists()
    assert set(scan_report_store(version).digests) == {S_A}


# =============================================================================
# publish_staged: the registry's one new writer
# =============================================================================
def test_publish_staged_renames_a_version_or_a_run_and_never_replaces(world, tmp_path):
    staging = tmp_path / "registry" / ".incoming" / "job-1"
    target = tmp_path / "registry"
    shutil.copytree(world.registry / "versions" / KG, staging / "versions" / KG)

    assert publish_staged(staging, target, KG) == (target / "versions" / KG).resolve()
    assert resolve_version(target, KG).identity.sha256 == \
        world.version(KG).identity.sha256
    assert not (staging / "versions" / KG).exists()

    shutil.copytree(world.registry / "versions" / KG, staging / "versions" / KG)
    with pytest.raises(FileExistsError):
        publish_staged(staging, target, KG)
    with pytest.raises(FileExistsError):
        publish_staged(staging, target, KG, K_A)
    shutil.rmtree(target / "versions" / KG / "reports" / K_A)
    published = publish_staged(staging, target, KG, K_A)
    assert published.name == K_A and (published / "report.json").is_file()
    assert not (staging / "versions" / KG / "reports" / K_A).exists()
    with pytest.raises(ValueError):
        publish_staged(staging, target, KG, "not-a-run")


def test_publish_staged_refuses_a_versions_folder_that_leads_out(world, tmp_path):
    from src.evaluation.cohort_registry import RegistryRefused

    staging = tmp_path / "registry" / ".incoming" / "job-1"
    shutil.copytree(world.registry / "versions" / KG, staging / "versions" / KG)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "registry" / "versions").symlink_to(outside)
    with pytest.raises(RegistryRefused):
        publish_staged(staging, tmp_path / "registry", KG)
    assert list(outside.iterdir()) == []


def test_publish_staged_refuses_a_label_that_is_not_one(world, tmp_path):
    """The label is checked before a path is made of it (`validate_label`):
    ``../escape`` would name a folder beside ``versions/`` in the staging and
    in the registry, and nothing is renamed (review Q2-R2)."""
    from src.evaluation.cohort_registry import CohortVersionRefused

    registry = tmp_path / "registry"
    staging = registry / ".incoming" / "job-1"
    (staging / "versions").mkdir(parents=True)
    shutil.copytree(world.registry / "versions" / KG, staging / "escape")
    with pytest.raises(CohortVersionRefused):
        publish_staged(staging, registry, "../escape")
    assert (staging / "escape" / "cohort.json").is_file()
    assert not (registry / "escape").exists()


# =============================================================================
# owned_staging
# =============================================================================
def test_the_staging_is_removed_on_every_way_out(world, target, tmp_path):
    """A refusal inside it leaves no ``<registry>/.incoming`` (S6), and neither
    does an end; one that was there with another job's staging stays."""
    package = tmp_path / "package"
    manifest = restamp(package, _package(world, package), f"results/{KG}/pairs.bin", b"x")
    with pytest.raises(pr.ResultsRefused):
        with pr.owned_staging(target.registry, "job-1") as staging:
            assert staging == target.registry.resolve() / ".incoming" / "job-1"
            _stage(world, target, manifest, package, staging)
    assert not (target.registry / ".incoming").exists()

    with pr.owned_staging(target.registry, "job-2"):
        (target.registry / ".incoming" / "job-other").mkdir()
    assert sorted(p.name for p in (target.registry / ".incoming").iterdir()) == ["job-other"]


def test_the_staging_refuses_an_incoming_folder_that_is_a_link(target, tmp_path):
    from src.evaluation.cohort_registry import RegistryRefused

    outside = tmp_path / "outside"
    outside.mkdir()
    (target.registry / ".incoming").symlink_to(outside)
    with pytest.raises(RegistryRefused):
        with pr.owned_staging(target.registry, "job-1"):
            pass
    assert list(outside.iterdir()) == []


def test_the_staging_refuses_a_job_id_that_is_not_a_name_or_one_already_there(target):
    for job_id in ("../x", ".hidden", "a/b", ""):
        with pytest.raises(ValueError):
            with pr.owned_staging(target.registry, job_id):
                pass
    (target.registry / ".incoming" / "job-1").mkdir(parents=True)
    (target.registry / ".incoming" / "job-1" / "kept").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        with pr.owned_staging(target.registry, "job-1"):
            pass
    assert (target.registry / ".incoming" / "job-1" / "kept").is_file()


# =============================================================================
# The scan reads what the import wrote
# =============================================================================
def test_the_scan_reads_each_imported_run_as_measured_on_another_server(world, target,
                                                                        tmp_path):
    _imported(world, target, tmp_path)
    scan = scan_report_store(resolve_version(target.registry, SUPPLIED))
    assert scan.imported == {S_A: {"package": PACKAGE, "imported_at": scan.imported[S_A][
        "imported_at"], "revision": "ab" * 20}}
    assert scan.imported_unread == frozenset()
    assert scan_report_store(world.version(SUPPLIED)).imported == {}
