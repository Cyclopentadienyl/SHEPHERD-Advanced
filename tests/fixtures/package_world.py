"""Servers for the package jobs' tests: what an export reads, and packages to import.

`docs/working/packages/SPEC.md` §G.1 (the package round, 2026-12-01). **Server A**
(`build_world`) is made by the production path only: the four synthetic source
files (`tests/fixtures/sources/`) got into a source store by the real
acquisition, a workspace built from them by `build_workspace` (so its dataset
record names the four by digest), and a base with its children trained on it
by `tests/fixtures/trained_children.py` (a gene child derives the gene
fixture first). With `measured`, A also keeps a results registry (lane Q3,
2026-12-02): a supplied data version imported from the workspace's own graph
by the registry's importer, and the disease child's ``last.pt`` measured on
it by the real measurement (`scripts/measure_scorer.py --record`), its
report kept in the version's store and registered in the ledger beside the
checkpoint. A test that changes A's files works on its own copy
(`copy_world`).

**A package** is written by the real export (`export_request`,
`src.evaluation.package_transfer.export_package`). A hostile one is made from
a good one: `restamp` replaces a member's bytes and makes the record agree
with them again (its digests, sizes, sources, fingerprint, the test results'
digests, and a checkpoint's entry as its own record says it, read as the
import reads it, re-encoded by `encode_manifest`), so a reader, not the
record, must refuse it; `drop` takes a member out of the files and the record;
`write_record` writes a record's JSON as given, for one the record's own
reader refuses.

Module: tests/fixtures/package_world.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
SOURCES = REPO / "tests" / "fixtures" / "sources"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
LAYOUT = "gatv2"
WORKSPACE = "fixture"
#: The data version a measured server A keeps, and the role it was imported for.
LABEL = "fixture-cohort"


def sha(data_or_path: Any) -> str:
    data = Path(data_or_path).read_bytes() if isinstance(data_or_path, Path) else data_or_path
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class World:
    """One server's folders: its workspaces root and the workspace in it, its
    source store and the digests kept there by role, the workspace's
    fingerprint, its runs by task (``base``, ``disease``, ``gene``) and, once
    measured, its results registry."""

    home: Path
    root: Path
    workspace: Path
    sources: Path
    digests: Mapping[str, str]
    fingerprint: str
    runs: Mapping[str, str]
    registry: Optional[Path] = None


def build_world(home: Path, tasks: Tuple[str, ...] = ("disease",), *,
                fixture: bool = True, measured: bool = False) -> World:
    """Server A in `home` (module docstring), CPU: a base and a child per
    task in `tasks` (5 s for a disease child; a gene child takes about 25 s
    more), with `fixture` the gene fixture derived for the workspace (as a
    gene child derives it first), and with `measured` its results registry,
    the disease child measured and registered there (`measure`)."""
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, build_workspace
    from tests.fixtures.trained_children import BASE_RUN, CHILD_RUNS, train_children

    home = Path(home)
    sources = home / "sources"
    sources.mkdir(parents=True)
    results = acquire(sources, [AcquireItem(role=role, method="server_file",
                                            path=SOURCES / name)
                                for role, name in FILES.items()],
                      job_id="sources-20261201-000000-a0a0a0", policy=None)
    assert all(result.kept for result in results), results
    digests = {entry.role: entry.sha256 for entry in source_store.list_store(sources)}
    workspace = home / "workspaces" / WORKSPACE
    build_workspace(WorkspaceBuildRequest(
        target=workspace,
        sources={role: SourceInput(source_store.resolve(sources, role, digest), digest)
                 for role, digest in digests.items()},
        feature_dim=64,
        samples=SampleBudget(num_train=200, num_val=50, val_disease_fraction=0.2, seed=42)),
        verify=verify_workspace)
    train_children(workspace, tasks=tasks)
    if fixture and "gene" not in tasks:
        import sys

        from scripts.setup_demo import DEMO_FIXTURE_DISTRACTORS

        sys.path.insert(0, str(REPO / "scripts"))
        from derive_task_fixture import derive

        derive(workspace, distractors=DEMO_FIXTURE_DISTRACTORS)
    runs = {"base": BASE_RUN, **{task: CHILD_RUNS[task] for task in tasks}}
    world = World(home, workspace.parent, workspace, sources, digests,
                  sha(workspace / "split_manifest.json"), runs)
    return measure(world) if measured else world


def measure(world: World, task: str = "disease") -> World:
    """`world` with its results registry (``<home>/registry``): the supplied
    data version `LABEL` imported from the workspace's own graph by the
    registry's importer (`tests/fixtures/registered_cohort.py`), and the
    `task` child's ``last.pt`` measured on it by the real measurement
    (`measure_scorer.main(... --record)`, CPU), which keeps its report in the
    version's store and registers it beside the checkpoint, with the
    registry as the deployment's (``SHEPHERD_REGISTRY``, put back after)."""
    import sys

    from src.config.server_settings import ENV_REGISTRY
    from tests.fixtures.registered_cohort import (
        graph_source_cases,
        import_version,
        write_source,
    )

    registry = world.home / "registry"
    registry.mkdir()
    import_version(registry, world.workspace,
                   write_source(world.home / "cases.json", graph_source_cases(world.workspace)),
                   label=LABEL, role="test")
    sys.path.insert(0, str(REPO / "scripts"))
    import measure_scorer

    before = os.environ.get(ENV_REGISTRY)
    os.environ[ENV_REGISTRY] = str(registry)
    try:
        code = measure_scorer.main([
            "--mode", task, "--checkpoint", str(run_dir(world, task) / "checkpoints" / "last.pt"),
            "--data-dir", str(world.workspace), "--cohort", LABEL, "--registry", str(registry),
            "--device", "cpu", "--record"])
    finally:
        if before is None:
            os.environ.pop(ENV_REGISTRY, None)
        else:
            os.environ[ENV_REGISTRY] = before
    assert code == 0, code
    return replace(world, registry=registry)


def copy_world(world: World, home: Path) -> World:
    """A copy of `world` in `home`, its links as links."""
    home = Path(home)
    shutil.copytree(world.home, home, symlinks=True, dirs_exist_ok=True)
    return replace(world, home=home, root=home / world.root.relative_to(world.home),
                   workspace=home / world.workspace.relative_to(world.home),
                   sources=home / world.sources.relative_to(world.home),
                   registry=None if world.registry is None
                   else home / world.registry.relative_to(world.home))


def kept_reports(world: World) -> Dict[str, Path]:
    """Each kept report's run directory in `world`'s registry by its run id
    (``versions/<label>/reports/<run_id>``, holding a ``report.json``)."""
    assert world.registry is not None
    return {path.name: path for path in sorted(
        (world.registry / "versions").glob("*/reports/*")) if (path / "report.json").is_file()}


def run_dir(world: World, task: str) -> Path:
    return world.workspace / "runs" / LAYOUT / world.runs[task]


def export_request(world: World, transfer: Path, *, name: str = "fixture-20261201",
                   task: Optional[str] = "disease", sources: bool = True,
                   results: bool = False,
                   job_id: str = "package_export-20261201-000000-e0e0e0", **changes: Any):
    """The export of `world`'s workspace (``task`` None) or of its `task`
    child with the base, into `transfer`, with its source files or not, and
    with `results` its registry's test results of the carried checkpoints."""
    from src.evaluation.package_transfer import ExportRequest

    runs: Tuple[Tuple[str, str], ...] = ()
    model = None
    if task is not None:
        runs = ((LAYOUT, world.runs["base"]), (LAYOUT, world.runs[task]))
        last = run_dir(world, task) / "checkpoints" / "last.pt"
        model = (LAYOUT, world.runs[task], "last.pt", sha(last))
    request = ExportRequest(
        transfer_dir=Path(transfer), device=os.stat(transfer).st_dev, name=name,
        contents="model" if task is not None else "workspace",
        workspace_dir=world.workspace, workspace_name=WORKSPACE,
        fingerprint=world.fingerprint, runs=runs, model=model,
        sources_dir=world.sources if sources else None,
        sources=dict(world.digests) if sources else {}, job_id=job_id,
        registry=world.registry if results else None)
    return replace(request, **changes)


def export(world: World, transfer: Path, **kwargs: Any) -> Path:
    """`export_request`'s package, written by the real export; its folder."""
    from src.evaluation.package_transfer import export_package

    return export_package(export_request(world, transfer, **kwargs), progress=None).path


def lineage_of(manifest: Any) -> Tuple[Any, ...]:
    """The generations of `manifest`'s ancestor runs as a package that leaves
    them out states them (SPEC I.1.2), base first: each from its run entry's
    words for its ``last.pt``, its checkpoints the files the run under it
    names first, then ``last.pt``, then the rest by name; the dataset the
    package's fingerprint. What the service's plan passes as ``--lineage``
    when the ancestors box is unticked (lane Q5)."""
    from src.kg.package_format import LINEAGE_FILES_MAX, Generation

    named = {(entry.parent_run, entry.parent_sha256) for run in manifest.runs
             for entry in run.checkpoints}
    out = []
    for run in manifest.runs:
        if run.role != "ancestor":
            continue
        top = next((entry for entry in run.checkpoints if entry.file == "last.pt"),
                   run.checkpoints[0])
        files = sorted(run.checkpoints, key=lambda entry: (
            (run.name, entry.sha256) not in named, entry.file != "last.pt", entry.file))
        out.append(Generation(
            run.layout, run.name, top.task, top.stage, top.operation, top.family_id,
            manifest.fingerprint, top.parent_run, top.parent_sha256, len(run.checkpoints),
            tuple((entry.file, entry.sha256) for entry in files[:LINEAGE_FILES_MAX])))
    return tuple(out)


def record_sha(package: Path) -> str:
    from src.kg.package_format import MANIFEST_NAME

    return sha(Path(package) / MANIFEST_NAME)


def _entry_said(target: Path, listed: Any) -> Any:
    """The checkpoint entry the file at `target` says by its own record, read
    as the import reads it (`read_checkpoint`, `read_model_record`,
    `package_transfer._facts`), since the import holds the record's words to
    the bytes (SPEC I.3.2); None for a file whose record cannot be read (a
    reader then refuses it)."""
    from src.evaluation.package_transfer import _facts
    from src.models.bundle.record import read_model_record
    from src.utils.checkpoint_io import read_checkpoint

    try:
        read = read_checkpoint(target, map_location="cpu", weights_only=True)
        record = read_model_record(read.checkpoint)
        return _facts(listed.file, read.identity.sha256, read.checkpoint, record).entry
    except Exception:  # noqa: BLE001 - any file its readers refuse keeps the listed words
        return None


def restamp(package: Path, path: str, data: bytes) -> str:
    """Replace the member `path` of `package` with `data` and make the record
    agree with it (module docstring); returns the record's new digest."""
    from src.kg.package_format import (
        MANIFEST_NAME,
        CheckpointEntry,
        Member,
        encode_manifest,
        read_manifest,
    )

    package = Path(package)
    manifest = read_manifest(package)
    old = next(member for member in manifest.members if member.path == path)
    target = package / path
    target.unlink()
    target.write_bytes(data)
    new = sha(data)

    def entry(layout: str, run: str, checkpoint: CheckpointEntry) -> CheckpointEntry:
        here = f"runs/{layout}/{run}/checkpoints/{checkpoint.file}"
        if here != path:
            return checkpoint
        return _entry_said(target, checkpoint) or replace(checkpoint, sha256=new)

    model = manifest.model
    if model is not None and f"runs/{model[0]}/{model[1]}/checkpoints/{model[2]}" == path:
        model = (*model[:3], new)
    results = manifest.results
    if results is not None:
        results = replace(
            results,
            versions=tuple(replace(version, manifest_sha256=new)
                           if f"results/{version.label}/cohort.json" == path else version
                           for version in results.versions),
            reports=tuple(replace(report, report_sha256=new)
                          if f"results/{report.label}/{report.run_id}/report.json" == path
                          else report for report in results.reports))
    changed = replace(
        manifest, sha256="",
        members=tuple(Member(path, len(data), new) if member == old else member
                      for member in manifest.members),
        runs=tuple(replace(run, checkpoints=tuple(entry(run.layout, run.name, checkpoint)
                                                  for checkpoint in run.checkpoints))
                   for run in manifest.runs),
        sources=tuple(replace(source, sha256=new) if f"sources/{source.filename}" == path
                      else source for source in manifest.sources),
        fingerprint=new if path == "workspace/split_manifest.json" else manifest.fingerprint,
        model=model, results=results)
    record = encode_manifest(changed)
    (package / MANIFEST_NAME).write_bytes(record)
    return sha(record)


def drop(package: Path, path: str) -> str:
    """Take the member `path` out of `package` and of its record (a
    checkpoint's entry too); returns the record's new digest."""
    from src.kg.package_format import MANIFEST_NAME, encode_manifest, read_manifest

    package = Path(package)
    manifest = read_manifest(package)
    (package / path).unlink()
    changed = replace(
        manifest, sha256="",
        members=tuple(member for member in manifest.members if member.path != path),
        runs=tuple(replace(run, checkpoints=tuple(
            checkpoint for checkpoint in run.checkpoints
            if f"runs/{run.layout}/{run.name}/checkpoints/{checkpoint.file}" != path))
            for run in manifest.runs))
    record = encode_manifest(changed)
    (package / MANIFEST_NAME).write_bytes(record)
    return sha(record)


def record_of(package: Path) -> Dict[str, Any]:
    from src.kg.package_format import MANIFEST_NAME

    return json.loads((Path(package) / MANIFEST_NAME).read_text())


def write_record(package: Path, record: Any = None, *, raw: Optional[bytes] = None) -> str:
    """The record of `package` replaced by `record` (as JSON) or `raw`
    bytes, as given; returns the record's digest."""
    from src.kg.package_format import MANIFEST_NAME

    data = raw if raw is not None else (json.dumps(record, sort_keys=True, indent=2)
                                        + "\n").encode("utf-8")
    (Path(package) / MANIFEST_NAME).write_bytes(data)
    return sha(data)


def tree(directory: Path) -> Dict[str, str]:
    """Every file under `directory` by its relative path, with its digest;
    a link by where it points."""
    directory = Path(directory)
    out = {}
    for here, dirs, files in os.walk(directory):
        for name in files + [d for d in dirs if os.path.islink(os.path.join(here, d))]:
            path = Path(here) / name
            key = path.relative_to(directory).as_posix()
            out[key] = (f"-> {os.readlink(path)}" if path.is_symlink() else sha(path))
    return out


__all__ = ["FILES", "LABEL", "LAYOUT", "SOURCES", "WORKSPACE", "World", "build_world",
           "copy_world", "drop", "export", "export_request", "kept_reports", "lineage_of",
           "measure", "record_of", "record_sha", "restamp", "run_dir", "sha", "tree",
           "write_record"]
