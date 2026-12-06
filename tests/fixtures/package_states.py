"""
The Datasets package panel's states, as the service and the runner answer them
==============================================================================
`docs/working/packages/SPEC.md` §E, §G.4 (lane P5-D, 2026-12-02): what the transfer folder
lists (`server_lists.PackageItem`, `Listing`), what a package adds here
(`packages.ImportPreview`) and the package jobs' records (`TrainingManager.last_job`'s
form), each built as the service builds it, with the fictional content of the mockups
(`docs/working/packages/mockups/`): a model package of another dataset
(``lab-a-disease-20261202``, its two earlier runs left out, with test results and source
files), an incomplete one, one of a newer format, and one of the same dataset as a
workspace here. A test or a walk state installs them with `answering` (the listing, the
preview and the folder's facts the page reads) and the runner's stand-ins
(`datasets_states.use_state`'s precedent): a real export or import is the service lanes'
(P3, P4) and the integration's; every value here is one their records produce.

Module: tests/fixtures/package_states.py
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

#: The fictional packages (the mockups' world).
LAB_A = "lab-a-disease-20261202"
INCOMPLETE = "demo-20261128"
NEWER = "lab-c-20261201"
SAME = "demo-disease-20261201"
FP_LAB_A = "7f3e2a91c04d58b3e6a0d9c2f17b44e8a9235c0d6e1f7a28b4c93d05e6f1a2b3"
MANIFEST_A = "9e8d7c6b5a493f2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e9f8a"
MANIFEST_SAME = "4c1e9a7b3d2f" + MANIFEST_A[12:]
REV = "cfb5de0a1b2c"
BASE_RUN, FT1_RUN, FT2_RUN = ("20261128-101500_base_ab12cd", "20261129-091000_disease_cd34ef",
                              "20261130-142000_disease-tuned_ef56ab")
EXPORT_JOB = "package_export-20261202-074000-ab12cd"
IMPORT_JOB = "package_import-20261202-080400-c3d4e5"
GB, MB = 10 ** 9, 10 ** 6


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def item(name: str, state: str = "complete", **kw: Any) -> Any:
    """A listed package as `server_lists.judge_package` makes it: a complete one with its
    record's values; one not read (newer, unreadable) with its folder's bytes only."""
    from src.api.services.server_lists import PackageItem

    if state in ("newer", "unreadable"):
        return PackageItem(name, state, kw.pop("problem", "made by a newer version"), None, None,
                           kw.pop("size_bytes", 1_100 * MB), None, None, None, 0, 0, 0, ())
    values = {"problem": None, "contents": "model", "created_at": "2026-12-02T07:44:00Z",
              "size_bytes": 1_500 * MB, "manifest_sha256": MANIFEST_A, "workspace_name": "lab-a",
              "fingerprint": FP_LAB_A, "runs": 1, "models": 2, "sources": 4, "missing": (),
              "files": 14, "results": 4, "revision": REV, "dirty": False}
    values.update(kw)
    return PackageItem(name=name, state=state, **values)


def listing(items: Sequence[Any], **kw: Any) -> Any:
    from src.api.services.server_lists import Listing

    return Listing(tuple(items), **kw)


def measured_id(i: int) -> str:
    """A test result's run id (`package_format.RUN_ID_PATTERN`): measured on 2026-12-01 at
    08:0<i>, of the model ``ab``×6."""
    return f"20261201T080{i}00Z-{'ab' * 6}-{i:08x}"


def preview(listed: Any, *, root: Optional[Path] = None, **kw: Any) -> Any:
    """What `listed` adds here, as `packages.preview_import` answers: by default a new dataset
    under its suggested name, one new run, two earlier runs not in it, the best weights of
    the continued model in one of them, four source files to add and four test results with
    two data versions to add."""
    from src.api.services.packages import ImportPreview

    values: Dict[str, Any] = {
        "same_as": (), "into": None, "suggested": "lab-a", "suggested_taken": False,
        "runs": (("gatv2", FT2_RUN, "new"),), "fixture": "none",
        "sources": tuple((role, "to_add") for role in ("mondo", "hpo", "phenotype_hpoa",
                                                       "genes_to_phenotype")),
        "sources_cause": None, "need_bytes": 1_470 * MB, "sources_bytes": 12 * MB,
        "free_bytes": 230 * GB,
        "nothing_to_add": False,
        "lineage_grey": 2, "best_weights_in": ("gatv2", FT1_RUN), "best_weights_file": "last.pt",
        "results": tuple(("lab-a-cohort" if i < 3 else "lab-a-val", measured_id(i), "to_add")
                         for i in range(4)),
        "results_versions": (("lab-a-cohort", "to_add"), ("lab-a-val", "to_add")),
        "results_cause": None, "results_causes": {}, "results_bytes": 18 * MB,
        "results_models": {f"{label}/{measured_id(i)}": ("gatv2", FT2_RUN, file)
                           for i, (label, file) in enumerate((
                               ("lab-a-cohort", "last.pt"), ("lab-a-cohort", "last.pt"),
                               ("lab-a-cohort", "best.pt"), ("lab-a-val", "last.pt")))}}
    values.update(kw)
    return ImportPreview(item=listed, **values, _manifest=SimpleNamespace(
        sha256=listed.manifest_sha256), _root=root)


def same_preview(listed: Any, into: str, *, root: Optional[Path] = None, **kw: Any) -> Any:
    """A package of a dataset a workspace here holds (`into`): one run already here and one
    new, three source files to add and one kept, three results to add and one here."""
    values: Dict[str, Any] = {
        "same_as": (into,), "into": into, "suggested": None,
        "runs": (("gatv2", FT1_RUN, "already_here"),
                 ("gatv2", "20261201-160500_disease-long_aa77bb", "new")),
        "sources": (("mondo", "already_kept"), ("hpo", "to_add"), ("phenotype_hpoa", "to_add"),
                    ("genes_to_phenotype", "to_add")),
        "need_bytes": 212 * MB, "sources_bytes": 9 * MB, "lineage_grey": 0,
        "best_weights_in": None,
        "results": (("demo-cohort", measured_id(1), "to_add"),
                    ("demo-cohort", measured_id(2), "to_add"),
                    ("demo-cohort", measured_id(3), "to_add"),
                    ("demo-cohort", measured_id(0), "already_here")),
        "results_versions": (("demo-cohort", "here"),), "results_bytes": 6 * MB,
        "results_models": {f"demo-cohort/{measured_id(i)}": (
            "gatv2", "20261201-160500_disease-long_aa77bb", "last.pt") for i in range(4)}}
    values.update(kw)
    return preview(listed, root=root, **values)


def folder(*, own_disk: bool = False, drive: Optional[str] = "STICK", name: str = "shepherd",
           free: int = 31_200 * MB, writable: bool = True) -> Any:
    from src.api.services.packages import FolderFacts

    return FolderFacts(device=42, free_bytes=free, writable=writable, own_disk=own_disk,
                       drive_name=None if own_disk else drive, folder_name=name)


# ---------------------------------------------------------------------------
# The runner's records of package jobs (`TrainingManager.last_job`)
# ---------------------------------------------------------------------------
def export_job(status: str, *, progress: Optional[Mapping[str, Any]] = None,
               package: str = "demo-20261202", workspace: str = "demo",
               include_sources: bool = True, ended: Optional[str] = None,
               error: Optional[str] = None, after_publish: bool = False,
               job_id: str = EXPORT_JOB) -> Dict[str, Any]:
    return {"job_id": job_id, "kind": "package_export", "noun": "A package export",
            "resource": "data", "status": status, "started": "2026-12-02T07:40:00Z",
            "ended": ended, "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"workspace": workspace, "package": package, "contents": "workspace",
                       "model": None, "runs": [], "include_sources": include_sources,
                       "sources": {}, "include_ancestors": True, "include_results": False,
                       "registry": None, "transfer_dir": "/media/secret/STICK/shepherd",
                       "device": 42},
            "progress": dict(progress or {}), "after_publish": after_publish}


def import_job(status: str, *, progress: Optional[Mapping[str, Any]] = None,
               package: str = LAB_A, name: str = "lab-a", action: str = "new",
               ended: Optional[str] = None, error: Optional[str] = None,
               include_results: bool = True, after_publish: bool = False,
               job_id: str = IMPORT_JOB) -> Dict[str, Any]:
    return {"job_id": job_id, "kind": "package_import", "noun": "A package import",
            "resource": "data", "status": status, "started": "2026-12-02T08:04:00Z",
            "ended": ended, "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"package": package, "manifest_sha256": MANIFEST_A,
                       "workspaces_root": "/srv/secret-root/ws",
                       "sources_dir": "/srv/secret-src",
                       "workspace": {"action": action, "name": name},
                       "runs": [{"layout": "gatv2", "name": FT2_RUN, "state": "new"}],
                       "sources": [{"role": role, "sha256": "a" * 64, "state": "to_add"}
                                   for role in ("mondo", "hpo", "phenotype_hpoa")],
                       "include_results": include_results,
                       "registry": "/srv/secret-registry" if include_results else None,
                       "results": [], "results_cause": None},
            "progress": dict(progress or {}), "after_publish": after_publish}


def slot_of(job: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The runner's running jobs while `job` holds the data slot."""
    return [{"job_type": job["kind"], "job_id": job["job_id"], "status": job["status"],
             "resource": "data", "noun": job["noun"]}]


@contextmanager
def answering(mp: Any, *, packages_listed: Optional[Any] = None,
              previews: Optional[Mapping[str, Any]] = None, facts: Optional[Any] = None,
              jobs: Optional[Mapping[str, Any]] = None, running: Sequence[Any] = ()
              ) -> Iterator[Dict[str, Any]]:
    """**The service and the runner answering as a state says** (`mp`: a `MonkeyPatch`): the
    transfer folder's listing, each package's preview by name, the folder's facts (the
    export plan's included, `packages.folder_facts`), and the runner's latest job of each
    kind and the jobs that run. Yields a record of what was asked (``previewed``: the
    packages previewed, in order)."""
    from src.api.services import packages, server_lists
    from src.api.services.training_manager import training_manager

    asked: Dict[str, Any] = {"previewed": [], "listed": 0}
    if packages_listed is not None:
        def _list(**_kw):
            asked["listed"] += 1
            return packages_listed
        mp.setattr(server_lists, "list_packages", _list)
    if previews is not None:
        def _preview(name, environ=None):
            asked["previewed"].append(name)
            if name not in previews:
                raise server_lists.ServerListRefused(f"no package {name} in the transfer folder")
            return previews[name]
        mp.setattr(packages, "preview_import", _preview)
    if facts is not None:
        mp.setattr(packages, "folder_facts", lambda folder, environ=None: facts)
    if jobs is not None:
        mp.setattr(training_manager, "last_job", lambda kind: dict(jobs).get(kind))
        mp.setattr(training_manager, "running_jobs", lambda: list(running))
        mp.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
    yield asked


#: **The gap above each box of a package form** (review UX-1: groups stand apart, 16 to 24 px
#: before a box, never the 8 px inside a group): a function the walks' pages run on the form's
#: body (its selector), the top of each box shown less the lowest bottom of the lines drawn
#: above it (null for a box with nothing above it; null for no body shown).
BOX_GAPS_JS = r"""(sel) => {
  const root = document.querySelector(sel);
  if (!root || !root.getClientRects().length) { return null; }
  const shown = (e) => e.getClientRects().length > 0;
  const boxes = [...root.querySelectorAll('.shep-pk-box')].filter(shown);
  const lines = [...root.querySelectorAll(
      'dl, p, h3, label, table, ol, .shep-reason, .shep-pk-listhd')]
    .filter((e) => shown(e) && !e.closest('.shep-pk-box'));
  return boxes.map((b) => { const top = b.getBoundingClientRect().top;
    const above = lines.map((e) => e.getBoundingClientRect().bottom).filter((y) => y <= top + 1);
    return above.length ? Math.round(top - Math.max(...above)) : null; });
}"""


__all__ = ["BOX_GAPS_JS", "EXPORT_JOB", "FP_LAB_A", "FT1_RUN", "FT2_RUN", "IMPORT_JOB",
           "INCOMPLETE", "LAB_A", "MANIFEST_A", "MANIFEST_SAME", "NEWER", "SAME", "answering",
           "export_job", "folder", "import_job", "item", "listing", "measured_id", "now_stamp",
           "preview", "same_preview", "slot_of"]


# ---------------------------------------------------------------------------
# The walked states (SPEC G.4; the mockups' states, `docs/working/packages/mockups/states.json`)
# ---------------------------------------------------------------------------
_IMPORT = [{"click": "#shep-ds-import"}, {"wait": "#shep-ds-pkg-hd [data-pkg]"}]
_EXPORT = [{"click": "#shep-ds-export"}, {"wait": "#shep-ds-pkg-hd [data-pkg='export']"}]


def _row(table: str, key: str) -> List[Dict[str, Any]]:
    row = f'{table} tr[data-key="{key}"]'
    return [{"click": f"{row} td:first-child"}, {"wait": f"{row}.shep-on"}]


def walk_states(world: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """**Each walked state of the package panel**: its tag, what the transfer folder lists and
    each package's preview, the folder's facts, the runner's jobs, the steps that reach it
    from the page's opening (`browser.UI_WALK_JS`' ``act``), whether a read-only viewer
    walks it (forms are an operator's only) and whether it is also shot stacked (the import
    preview, 960 x 1080). `world` is `datasets_states.build_world`'s: the workspace built
    from the four source files (`datasets_states.BUILT`) is the one exported."""
    from tests.fixtures.datasets_states import BUILT

    a, b, c = (item(LAB_A),
               item(INCOMPLETE, "incomplete", contents="workspace", runs=0, results=0,
                    missing=("workspace/kg.json", "workspace/node_features.pt",
                             "sources/mondo.obo"), size_bytes=674 * MB),
               item(NEWER, "newer"))
    same = item(SAME, manifest_sha256=MANIFEST_SAME, size_bytes=1_246 * MB, runs=2)
    three = listing([a, b, c])
    previews = {LAB_A: preview(a, root=world["workspaces"]),
                SAME: same_preview(same, "demo", root=world["workspaces"])}
    # More test results than the form names, one under a long version name: the rest behind
    # "And 3 more" (the review of ce5406a, RV-5 and RV-7: no walked state drew that path).
    long_name = "lab-a-cohort-with-a-rather-long-version-name"
    many_results = tuple((long_name if i % 2 else "lab-a-val", measured_id(i), "to_add")
                         for i in range(7))
    many = preview(a, root=world["workspaces"], results=many_results,
                   results_versions=((long_name, "to_add"), ("lab-a-val", "to_add")),
                   results_models={f"{label}/{run_id}": ("gatv2", FT2_RUN, "last.pt")
                                   for label, run_id, _state in many_results})
    built = _row("#shep-ds-table", BUILT)
    lab_a = _row("#shep-ds-pkg-table", LAB_A)
    running_import = import_job("running", progress={
        "stage": "models", "done": 312 * MB, "total": 808 * MB, "unit": "bytes"})
    running_export = export_job("running", workspace=BUILT, progress={
        "stage": "copying", "done": 312 * MB, "total": 674 * MB, "unit": "bytes"})
    failed_import = import_job("failed", ended=now_stamp(), progress={
        "stage": "reading", "items": {"refusal": {
            "cause": "differs", "reason": "workspace/kg.json does not match the package: its "
                                          "checksum (SHA-256) differs."}}})
    failed_export = export_job("failed", workspace=BUILT, ended=now_stamp(), progress={
        "stage": "verifying", "items": {"refusal": {
            "cause": "read_back", "reason": "the drive did not keep kg.json as written."}}})
    drive, own = folder(), folder(own_disk=True)
    return [
        {"tag": "openers", "steps": built, "read_only": True},
        {"tag": "transfer-unset", "steps": built, "transfer": None, "read_only": False},
        {"tag": "import-not-there", "steps": _IMPORT, "transfer": "missing"},
        {"tag": "import-empty", "steps": _IMPORT, "listing": listing([]), "facts": drive},
        {"tag": "import-own-disk", "steps": _IMPORT, "listing": listing([]), "facts": own},
        {"tag": "import-not-packages", "steps": _IMPORT, "facts": drive,
         "listing": listing([], skipped=1, not_packages=("shepherd",))},
        {"tag": "import-packages", "steps": _IMPORT, "listing": three, "facts": drive},
        {"tag": "import-chosen", "steps": [*_IMPORT, *lab_a], "listing": three,
         "previews": previews, "facts": drive, "stacked": True},
        {"tag": "import-many", "steps": [*_IMPORT, *lab_a], "listing": three,
         "previews": {**previews, LAB_A: many}, "facts": drive},
        {"tag": "import-same", "steps": [*_IMPORT, {"wait": "#shep-ds-pkg-results"}],
         "listing": listing([same]), "previews": previews, "facts": drive},
        {"tag": "import-incomplete", "steps": [*_IMPORT, *_row("#shep-ds-pkg-table", INCOMPLETE)],
         "listing": three, "facts": drive},
        {"tag": "import-running", "steps": [], "jobs": {"package_import": running_import},
         "running": slot_of(running_import), "read_only": True},
        {"tag": "import-failed", "steps": [], "jobs": {"package_import": failed_import},
         "listing": three, "previews": previews, "facts": drive, "read_only": True},
        {"tag": "export-form", "steps": [*built, *_EXPORT], "facts": drive},
        {"tag": "export-sources", "steps": [*built, *_EXPORT, {"click": "#shep-ds-pkg-sources input"},
                                            {"wait": "#shep-ds-pkg-size", "text": "with the source"}],
         "facts": drive},
        {"tag": "export-own-disk", "steps": [*built, *_EXPORT], "facts": own},
        {"tag": "export-running", "steps": [], "jobs": {"package_export": running_export},
         "running": slot_of(running_export), "read_only": True},
        {"tag": "export-failed", "steps": [], "jobs": {"package_export": failed_export},
         "facts": drive, "read_only": True},
        # The ends this tab's own job leads to (E.3, E.6), its start answered by a job that
        # published at once (``publish``): an export keeps its end until Close; an import gives
        # way to the workspace it went into, selected, its outcome first. The import last: it
        # adds a workspace (a copy of demo, its fingerprint demo's) to the world.
        {"tag": "export-done", "steps": [*built, *_EXPORT, {"click": "#shep-ds-pkg-go"},
                                         {"wait": "#shep-ds-pkg-panel", "text": "Exported at"}],
         "facts": drive, "publish": "export"},
        {"tag": "import-done", "steps": [*_IMPORT, *lab_a, {"click": "#shep-ds-pkg-go"},
                                         {"wait": "#shep-ds-details", "text": "imported from"}],
         "listing": three, "previews": previews, "facts": drive, "publish": "import"},
    ]


__all__ += ["walk_states"]
