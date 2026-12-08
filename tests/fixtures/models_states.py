"""
The Models page's package states, served for a walk and a look
===============================================================
Lane P5-M (`docs/working/packages/SPEC.md` E.6, E.7, I.4 to I.6, I.12): the
states Models draws for a package, by the real dashboard
(`app.create_gradio_app`, served as the API mounts it: `served_page.served`),
from real folders on disk, so the shared layout walk measures each one.

**The world** (`build_world`): the demo graph as a workspace (``demo``) with a
base run and two disease fine-tunes, each of the exact parent file before it
(the family graph's chain, written as `tests.unit.test_task_first_selection`
writes checkpoints: model records, nothing trained), the last fine-tune's
``last.pt`` naming its parent run's ``last.pt`` as its best weights (so the
export, its ancestors left out, names them); a second workspaces folder
holding ``lab-a``, the same dataset with only the last fine-tune's run and the
import record of the package it came in, which recorded the two runs above it
(not carried: the grey lineage, I.4); a results registry with one disease result
of the last fine-tune measured here and one of lab-a's copy marked as imported
(`report_store.write_imported`: "Measured on another server", I.5); an empty
transfer folder (on this server's own disk).

**A state** (`STATES`, `use_state`) chooses the workspaces folder, whether the
transfer folder is set (``no_transfer``: idle with none set, so Export with its
workspace… is dimmed by its phrase "Needs a transfer folder"), whether the last
fine-tune's run is being trained now (``live_run``: idle, so Export is dimmed by
its own longer line, `packages.LIVE_RUN`), and what the runner answers for the
latest package export (none, running, done, failed): stand-ins of
`TrainingManager.last_job`, `running_jobs`, `busy_reason` and `writing_run_dirs`,
as the Datasets states do; every state here is one a job's record produces.

Module: tests/fixtures/models_states.py
"""
from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Tuple

BASE = "20261128-101500_base_ab12cd"
FT1 = "20261129-091000_disease_cd34ef"
FT2 = "20261130-142000_disease-tuned_ef56ab"
PACKAGE = "demo-disease-20261202"
EXPORT_JOB = "package_export-20261202-074000-ab12cd"
#: The states walked: each the workspaces folder shown and the latest export.
STATES = ("idle", "no_transfer", "live_run", "running", "done", "failed", "gone", "grey")


def _put(ws: Path, run: str, name: str, payload: Dict[str, Any], stamp: float) -> str:
    from src.utils.checkpoint_io import write_checkpoint

    path = ws / "runs" / "gatv2" / run / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = write_checkpoint(payload, path)
    os.utime(path, (stamp, stamp))
    return sha


def build_world(base: Path) -> Dict[str, Any]:
    """The folders every state names (the module docstring), and the digests the
    tests read back."""
    from src.evaluation.report_store import write_imported
    from src.kg.package_format import IMPORT_RECORD_PREFIX, encode_import_record
    from src.utils.fingerprint import file_sha256
    from tests.fixtures.model_records import register, report_for, version_block
    from tests.fixtures.registered_cohort import write_demo_workspace
    from tests.unit import test_task_first_selection as bundles
    from tests.unit.test_evaluation_sidecar import DISEASE_METRICS

    root, grey_root = base / "workspaces", base / "workspaces-b"
    transfer, registry = base / "transfer", base / "registry"
    for folder in (root, grey_root, transfer, registry):
        folder.mkdir(parents=True, exist_ok=True)
    ws = write_demo_workspace(root / "demo")
    fingerprint = file_sha256(ws / "split_manifest.json")
    meta = {"checkpoint_kind": "weights", "training_input_digests": {"split_manifest": fingerprint}}
    t0 = time.mktime((2026, 11, 28, 10, 40, 0, 0, 0, -1))
    shas: Dict[Tuple[str, str], str] = {}
    for index, name in enumerate(("model-03.pt", "model-05.pt", "last.pt")):
        payload = bundles._record_payload(logs={"val_lp_accuracy": 0.71 + index / 50},
                                          family_id=BASE)
        payload["operation"] = "new"
        shas[(BASE, name)] = _put(ws, BASE, name, {**payload, **meta, "epoch": 3 + 2 * index},
                                  t0 + index * 600)
    chain = ((FT1, BASE, "model-03.pt", ("model-04.pt", "last.pt"), 86400),
             (FT2, FT1, "last.pt", ("model-02.pt", "last.pt"), 2 * 86400 + 4 * 3600))
    for run, parent, parent_file, files, later in chain:
        for index, name in enumerate(files):
            named = {"sha256": shas[(parent, parent_file)], "run": parent}
            payload = bundles._record_payload("disease", logs={"val_pooled_mrr": 0.38 + index / 40},
                                              parent=named, family_id=BASE)
            payload["operation"] = "finetune"
            payload["weight_transfer"] = {"parts": {
                "input": "trainable", "encoder": "trainable",
                "lp_head": "trainable", "task_head": "trainable"}}
            if (run, name) == (FT2, "last.pt"):
                # Its best weights are its parent run's file (a continued run whose best
                # epoch came before it continued): the export names them while that run is
                # left out (the owner's D3 of 2026-12-06).
                payload["callbacks"] = {"best_weights_source": {
                    "kind": "file", "file": f"../../{FT1}/checkpoints/last.pt",
                    "sha256": shas[(FT1, "last.pt")]}}
            shas[(run, name)] = _put(ws, run, name, {**payload, **meta, "epoch": 4 + 2 * index},
                                     t0 + later + index * 600)
    # lab-a: the same dataset, the last fine-tune's run alone, and the import record of the
    # package it came in, which recorded the two runs above it (not carried).
    lab = grey_root / "lab-a"
    shutil.copytree(ws, lab, ignore=shutil.ignore_patterns("runs"))
    shutil.copytree(ws / "runs" / "gatv2" / FT2, lab / "runs" / "gatv2" / FT2)

    def generation(run: str, files: Tuple[str, ...], parent: Any, task: Any) -> Dict[str, Any]:
        return {"layout": "gatv2", "run": run, "task": task,
                "stage": "base" if parent is None else "finetune",
                "operation": "new" if parent is None else "finetune", "family_id": BASE,
                "dataset_fingerprint": fingerprint,
                "parent_run": parent[0] if parent else None,
                "parent_sha256": shas[parent] if parent else None, "files": len(files),
                "checkpoints": [{"file": f, "sha256": shas[(run, f)]} for f in files],
                "carried": False}

    record = {"job_id": "package_import-20261202-081000-a0a0a0",
              "imported_at": "2026-12-02T08:10:00Z",
              "package": {"name": PACKAGE, "manifest_sha256": "9" * 64,
                          "created_at": "2026-12-01T08:00:00Z", "revision": None},
              "workspace": "new", "fixture": "none", "runs": [], "sources": [],
              "lineage": [generation(BASE, ("model-03.pt", "model-05.pt", "last.pt"), None, None),
                          generation(FT1, ("model-04.pt", "last.pt"), (BASE, "model-03.pt"),
                                     "disease")]}
    (lab / f"{IMPORT_RECORD_PREFIX}{record['job_id']}.json").write_bytes(
        encode_import_record(record))
    # Two disease results of the last fine-tune: one measured here, one of lab-a's copy
    # marked as imported.
    block = version_block("demo-cohort", "research_selection")
    checkpoint = ws / "runs" / "gatv2" / FT2 / "checkpoints" / "last.pt"
    register(registry, checkpoint,
             report_for(shas[(FT2, "last.pt")], block,
                        metrics={**DISEASE_METRICS, "pooled_mrr": 0.4012}),
             registered_at="2026-12-01T07:44:00Z")
    report_path, kept = register(
        registry, lab / "runs" / "gatv2" / FT2 / "checkpoints" / "last.pt",
        report_for(shas[(FT2, "last.pt")], block,
                   metrics={**DISEASE_METRICS, "pooled_mrr": 0.3988}),
        registered_at="2026-12-02T08:12:00Z")
    write_imported(report_path.parent, package=PACKAGE, manifest_sha256="9" * 64,
                   report_sha256=file_sha256(report_path),
                   checkpoint_sha256=shas[(FT2, "last.pt")], revision=None)
    return {"root": root, "grey_root": grey_root, "transfer": transfer, "registry": registry,
            "demo": ws, "lab": lab, "shas": shas, "fingerprint": fingerprint}


def _job(status: str, sha256: str = "a" * 64, **more: Any) -> Dict[str, Any]:
    """The latest export in `status`, of FT2's latest save as the world holds it (`sha256`, its
    file's digest where the world names it: the export's record holds the file's digest)."""
    inputs = {"workspace": "demo", "package": PACKAGE, "contents": "model",
              "model": {"workspace": "demo", "key": f"gatv2/{FT2}/last.pt", "layout": "gatv2",
                        "run": FT2, "file": "last.pt", "sha256": sha256},
              "runs": [f"gatv2/{FT2}"], "include_sources": False, "sources": {},
              "include_ancestors": False, "include_results": True, "registry": None,
              "transfer_dir": None, "device": 1}
    return {"job_id": EXPORT_JOB, "kind": "package_export", "job_type": "package_export",
            "status": status, "started": "2026-12-02T07:40:00Z", "ended": None,
            "inputs": inputs, "progress": {}, **more}


def runner_answers(state: str, world: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Any]]:
    """What the runner answers in `state`: the latest export by kind, and the jobs holding a
    slot."""
    shas = world.get("shas") if isinstance(world, Mapping) else None
    sha = (shas or {}).get((FT2, "last.pt")) or "a" * 64
    if state == "running":
        job = _job("running", sha, progress={"stage": "copying", "unit": "bytes",
                                              "done": 312_000_000, "total": 674_000_000,
                                              "items": {}})
        return ({"package_export": job},
                [{"resource": "data", "job_type": "package_export", "noun": "A package export",
                  "job_id": EXPORT_JOB, "status": "running"}])
    if state == "done":
        job = _job("completed", sha, ended="2026-12-02T07:44:00Z",
                   progress={"stage": "published", "items": {"results": {
                       "level": "carried", "counts": {"reports": 4, "not_kept": 1}}}})
        return {"package_export": job}, []
    if state in ("failed", "gone"):
        job = _job("failed", sha, ended="2026-12-02T07:43:00Z",
                   progress={"stage": "copying", "items": {"refusal": {
                       "level": "refused", "cause": "no_space",
                       "reason": "The drive has 120 MB free, and the package needs 674 MB."}}})
        if state == "gone":
            # The file the export recorded is not listed in its workspace now (BACKLOG 98's
            # record outliving its file; the review of 0b1ce7c, RV-2).
            job["inputs"]["model"] = {**job["inputs"]["model"], "file": "model-99.pt",
                                      "key": f"gatv2/{FT2}/model-99.pt"}
        return {"package_export": job}, []
    return {}, []


@contextmanager
def use_state(state: str, world: Mapping[str, Any], after: Any = None) -> Iterator[None]:
    """**The service in `state`** while the block runs: its settings name the state's folders
    (`SHEPHERD_DEPLOYMENT_MODE=M1`: D8 allows a request on this machine, refuses a forwarded
    one), and the runner answers as `runner_answers` says. With `after`, Cancel export
    (`TrainingManager.cancel_job`) ends the running export in that state instead (done or
    failed), so a walk reaches an end drawn where a running export was shown."""
    import pytest

    from src.api.services.training_manager import training_manager

    if state not in STATES:
        raise ValueError(f"no Models state {state!r}")
    jobs, running = runner_answers(state, world)

    def cancel(job_id):
        ended, _slots = runner_answers(after, world)
        jobs.clear()
        jobs.update(ended)
        running.clear()
        return {"success": True, "job_id": job_id}

    with pytest.MonkeyPatch.context() as mp:
        if after is not None:
            mp.setattr(training_manager, "cancel_job", cancel)
        mp.setenv("SHEPHERD_DEPLOYMENT_MODE", "M1")
        mp.setenv("SHEPHERD_WORKSPACES_ROOT",
                  str(world["grey_root"] if state == "grey" else world["root"]))
        mp.setenv("SHEPHERD_REGISTRY", str(world["registry"]))
        if state == "no_transfer":
            mp.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
        else:
            mp.setenv("SHEPHERD_TRANSFER_DIR", str(world["transfer"]))
        real = training_manager.last_job
        mp.setattr(training_manager, "last_job",
                   lambda kind: jobs.get(kind) if kind == "package_export" else real(kind))
        mp.setattr(training_manager, "running_jobs", lambda: list(running))
        mp.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
        if state == "live_run":
            live = (world["root"] / "demo" / "runs" / "gatv2" / FT2,)
            mp.setattr(training_manager, "writing_run_dirs", lambda: live)
        yield


def _steps(ft2: str) -> dict[str, list[dict[str, Any]]]:
    """The steps that bring the walk to a state's view (`browser.UI_WALK_JS`' ``act``), for the
    last fine-tune's run named `ft2`."""
    pick = [{"click": f'button.shep-fam-body[data-run*="{ft2}"]'},
            {"wait": "#shep-mp-detail-hd h2[data-key]"}]
    return {
        "BY_FAMILY": [{"click": '#shep-mp-order label:has-text("By family")'}, {"wait": ".shep-fam"}],
        "PICK_FT2": pick,
        # In ``demo`` the last fine-tune is a grandchild, folded under its parent until a search
        # finds it (`model_list.graph_shape`).
        "FIND_FT2": [{"fill": "#shep-models-research-search textarea, #shep-models-research-search input",
                      "value": "disease-tuned"}, {"wait": f'button.shep-fam-body[data-run*="{ft2}"]'}, *pick],
        "OPEN": [{"click": "#shep-mp-export"}, {"wait": "#shep-mp-export-go"}],
        "CHOICES": [{"click": "#shep-mp-export-ancestors input"},
                    {"wait": "#shep-mp-export-ancestors-lines .shep-reason"},
                    {"click": "#shep-mp-export-results input"},
                    {"wait": "#shep-mp-export-results-lines .shep-pk-sub", "text": "kept here"}],
        "RESULTS": [{"click": "#shep-mp-seg label:has(input[value='results'])"}, {"wait": ".shep-rs-tbl"},
                    {"reveal": ".shep-rs-tbl .shep-measured"}],
        # Newest first (the default order): the last fine-tune's run unfolded and its latest save
        # picked in the tree (review UX-6 measures Results in both orders).
        "PICK_FT2_NEWEST": [{"click": f'tr.shep-tree-run[data-fold*="{ft2}"] button.shep-fold'},
                            {"wait": f'tr[data-key*="{ft2}/last.pt"]'},
                            {"click": f'tr[data-key*="{ft2}/last.pt"] td:first-child'},
                            {"wait": "#shep-mp-detail-hd h2[data-key]"}],
        "PARENT": [{"click": "#shep-mp-detail-top details[data-keep^='recorded:'] > summary"},
                   {"wait": "#shep-mp-detail-top details[data-keep^='recorded:'][open] dl"}],
        # Two results of the family chosen in Results' "Chosen results" (each a select's option,
        # the first and then the first not yet chosen), Compare drawn and brought into view.
        "COMPARE": [{"click": "#shep-rs-chosen input"}, {"click": '[role="option"] >> nth=0'},
                    {"click": "#shep-rs-chosen input"},
                    {"click": '[role="option"]:not([aria-selected="true"]) >> nth=0'},
                    {"click": "#shep-rs-tables"}, {"wait": "#shep-rs-compare table"},
                    {"reveal": "#shep-rs-compare table"}],
    }


_S = _steps(FT2)
BY_FAMILY, PICK_FT2, FIND_FT2, OPEN = _S["BY_FAMILY"], _S["PICK_FT2"], _S["FIND_FT2"], _S["OPEN"]
CHOICES, RESULTS, PICK_FT2_NEWEST, PARENT = _S["CHOICES"], _S["RESULTS"], _S["PICK_FT2_NEWEST"], _S["PARENT"]

View = tuple[str, str, Any, list[dict[str, Any]]]


def views(ft2: str | None = None) -> tuple[View, ...]:
    """**Each view walked**: ``(tag, state, after, steps)`` (`use_state`), for the last fine-tune's
    run named `ft2` (the module's `FT2`, as it is when this is called: a long-names walk serves its
    names stretched, `conditions.stretch`, and asks for the views again)."""
    s = _steps(ft2 or FT2)
    by_family, find, pick = s["BY_FAMILY"], s["FIND_FT2"], s["PICK_FT2"]
    return (
        ("M1_foot", "idle", None, [*by_family, *find]),
        ("M0_no_transfer", "no_transfer", None, [*by_family, *find,
                                                 {"wait": "#shep-mp-export-note .shep-why-line"}]),
        ("M0_live_run", "live_run", None, [*by_family, *find,
                                           {"wait": "#shep-mp-export-note .shep-reason"}]),
        ("M2_aside", "idle", None, [*by_family, *find, *s["OPEN"]]),
        ("M3_choices", "idle", None, [*by_family, *find, *s["OPEN"], *s["CHOICES"]]),
        ("X5_running", "running", None, [{"wait": "#shep-mp-export-cancel"}]),
        ("M4_done", "running", "done", [{"click": "#shep-mp-export-cancel"},
                                        {"wait": "#shep-mp-export-lead .shep-st-ok"}]),
        ("X7_failed", "running", "failed", [{"click": "#shep-mp-export-cancel"},
                                            {"wait": "#shep-mp-export-lead .shep-st-error"}]),
        # Its recorded file gone: Export again dimmed, why under it (the review of 0b1ce7c, RV-2).
        ("X8_gone", "running", "gone", [{"click": "#shep-mp-export-cancel"},
                                        {"wait": "#shep-mp-export-line .shep-reason"}]),
        ("G1_grey", "grey", None, [*by_family, *pick, {"wait": ".shep-fam-gone"}]),
        ("G2_parent", "grey", None, [*by_family, *pick, *s["PARENT"]]),
        ("T1_results", "grey", None, [*by_family, *pick, *s["RESULTS"]]),
        ("T2_results_newest", "grey", None, [*s["PICK_FT2_NEWEST"], *s["RESULTS"]]),
        # Compare of two results in the shared table frame (LR3b).
        ("C1_compare", "grey", None, [*by_family, *pick, *s["RESULTS"], *s["COMPARE"]]),
    )


#: Each view walked (`views`), under the module's own names.
VIEWS: tuple[View, ...] = views()


__all__ = ["BASE", "EXPORT_JOB", "FT1", "FT2", "PACKAGE", "STATES", "VIEWS", "build_world",
           "runner_answers", "use_state", "views"]
