"""
The Datasets page's states, served for a walk (A17) and a look
==============================================================
The Datasets round's T06 (`docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§5.6, A17): every state of the page's three views drawn by the real dashboard
(`app.create_gradio_app`, mounted as the API mounts it: `served_page.served`),
from real folders on disk, so the shared layout walk measures each one as an
operator and as a read-only viewer sees it.

**The world** (`build_world`, once a module): a source files folder holding
all four roles (kept by the real acquisition from the synthetic source set,
`tests/fixtures/sources`, with a second, older MONDO beside them), one holding
three (MONDO also with a digest-named file of no receipt: its version
"Unknown", "+1 not checked"), and an empty one; a workspaces folder with a
workspace built from the four files by the one build and the synthetic demo,
and an empty one; a results registry with two versions mapped against the
demo's graph (a supplied cohort and a generated validation split) and an empty
one; an import folder with a case file and a MONDO file.

**A state** (`STATES`, `use_state`) chooses which of those the settings name and
what the runner answers: no data job, a download running (a declared total, or
bytes received with none), a build running, and both kinds failed, cancelled or
interrupted. The runner's answers are stand-ins (`TrainingManager.last_job`,
`running_jobs`, `busy_reason`): a real download or build is the integration
lane's (A20), and every state here is one the job records produce. "Serving
reads this workspace" (a workspace with a model) comes from the status's
``current_data_dir``; a saved source address not in effect yet (the Sources
view's one-line warning) from the source settings' ``pending``.

**What each state shows** (`views`): the view switch's views that state
changes, each reached by acting on the page as a reader does (`browser.UI_WALK_JS`'
``act``): a view chosen, a row chosen, a form opened. Two states are reached
only by an operator's acts and are walked for an operator only: the build form
and the source form, and Evaluation data's import form with a preview made and
then changed (its two-line warning, E5). So are the two states of a file sent
from this computer (Sources' Add a file › This computer, stage G4): **sending**
(S9: the page's request to the receiver held unanswered in the walk's browser,
so the control's sending line stays) and **sent** (the request answered with
the id of a file the real receiver staged in this process, `use_state`'s
answer, which the page's handler then resolves as the server's).

Module: tests/fixtures/datasets_states.py
"""
from __future__ import annotations

import hashlib
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

SOURCE_FIXTURE = Path(__file__).resolve().parent / "sources"
SOURCE_FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
                "genes_to_phenotype": "genes_to_phenotype.txt"}
SOURCES_JOB = "sources-20261129-074500-abcdef"
BUILD_JOB = "build-20261129-075200-ab12cd"
#: The workspace built from the four files, and the synthetic one whose model is served.
BUILT, DEMO = "fixture-2026-11", "demo"

#: **The states walked**, in order: each a world (which folders the settings name) and what
#: the runner answers for the latest sources job and the latest build.
STATES = ("zero", "empty", "partial", "downloading", "receiving", "building", "failed",
          "cancelled", "interrupted", "sending", "sent")
#: The states only an operator's acts reach (`views` walks them for an operator only).
OPERATOR_STATES = ("receiving", "sending", "sent")
#: The file a walk sends for MONDO from this computer (`views`' sending and sent states).
SENT_NAME = "mondo-2026-11-03.obo"

#: **A long error** (the A17 state): a download refused as an HTML page after three hops,
#: and a build refused by the shared allocation rule, each in the server's own words.
LONG_DOWNLOAD_ERROR = (
    "Received 35.8 MB from the second address after 3 redirects: the server answered "
    "200 with text/html, a sign-in or error page, not an ontology. The first line reads "
    "'<!doctype html><html><head><title>Access denied</title>'. Nothing was kept, and the "
    "next address was not tried, because a file that arrives whole and fails its check "
    "stops the list.")
LONG_BUILD_ERROR = (
    "Process exited with code 1\n\n--- Last output ---\n"
    "num_train is 2,400, which cannot cover the 2,914 diseases allocated to training. Every "
    "allocated disease must receive at least one sample, so the budget must be at least the "
    "number of allocated diseases (raise it, or lower the validation fraction so fewer "
    "diseases are allocated). Nothing was written.")
#: What that build's child reports in its progress: the field its refusal is about, with
#: the words after its name (`JobProgress.refused`), which the page names by its label.
LONG_BUILD_REFUSED = {"num_train": (
    " is 2,400, which cannot cover the 2,914 diseases allocated to training. Every allocated "
    "disease must receive at least one sample, so the budget must be at least the number of "
    "allocated diseases (raise it, or lower the validation fraction so fewer diseases are "
    "allocated).")}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_world(base: Path) -> Dict[str, Any]:
    """Every folder the states name, under `base` (see the module's docstring)."""
    from src.evaluation.cohort_registry import commit_import, prepare_generated_import
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, build_workspace
    from src.ontology.download import DestinationPolicy
    from tests.fixtures.registered_cohort import (graph_source_cases, import_version,
                                                  write_demo_workspace, write_source)

    base = Path(base)
    folders = {name: base / name for name in (
        "sources", "sources_partial", "sources_empty", "workspaces", "workspaces_empty",
        "registry", "registry_empty", "intake", "picked")}
    for folder in folders.values():
        folder.mkdir(parents=True)
    picked = folders["picked"]
    for name in SOURCE_FILES.values():
        shutil.copyfile(SOURCE_FIXTURE / name, picked / name)
    acquire(folders["sources"], [AcquireItem(role=role, method="server_file", path=picked / name)
                                 for role, name in SOURCE_FILES.items()],
            job_id="sources-20261129-000000-abcdef", policy=DestinationPolicy())
    digests = {e.role: e.sha256 for e in source_store.list_store(folders["sources"])}
    paths = {role: source_store.resolve(folders["sources"], role, sha)
             for role, sha in digests.items()}
    build_workspace(WorkspaceBuildRequest(
        target=folders["workspaces"] / BUILT,
        sources={role: SourceInput(paths[role], digests[role]) for role in SOURCE_FILES},
        feature_dim=64, samples=SampleBudget(num_train=200, num_val=50,
                                             val_disease_fraction=0.2, seed=42)),
        verify=verify_workspace)
    older = (SOURCE_FIXTURE / "mondo.obo").read_text(encoding="utf-8").replace(
        "2026-11-03", "2026-10-01")
    (picked / "mondo-older.obo").write_text(older, encoding="utf-8")
    acquire(folders["sources"], [AcquireItem(role="mondo", method="server_file",
                                             path=picked / "mondo-older.obo")],
            job_id="sources-20261129-010000-abcdef", policy=DestinationPolicy())
    # Three roles of four, and a MONDO file the store keeps by its digest with no receipt.
    acquire(folders["sources_partial"],
            [AcquireItem(role=role, method="server_file", path=picked / SOURCE_FILES[role])
             for role in ("mondo", "hpo", "phenotype_hpoa")],
            job_id="sources-20261128-090000-abcdef", policy=DestinationPolicy())
    stray = b"format-version: 1.2\ndata-version: unknown\n"
    sha = hashlib.sha256(stray).hexdigest()
    (folders["sources_partial"] / "mondo" / sha).mkdir(parents=True)
    (folders["sources_partial"] / "mondo" / sha / source_store.canonical_name("mondo", "obo")) \
        .write_bytes(stray)
    demo = write_demo_workspace(folders["workspaces"] / DEMO)
    import_version(folders["registry"], demo,
                   write_source(base / "cases.json", graph_source_cases(demo)),
                   label="ref-demo", role="demo")
    plan = prepare_generated_import(folders["registry"], demo, "gen-val", "val")
    commit_import(plan, folders["registry"], plan.preview_id)
    write_source(folders["intake"] / "clinic-cases.json", graph_source_cases(demo))
    shutil.copyfile(SOURCE_FIXTURE / "mondo.obo", folders["intake"] / "mondo-2026-11-03.obo")
    return {**folders, "digests": digests, "demo": demo}


# ---------------------------------------------------------------------------
# The runner's answers
# ---------------------------------------------------------------------------
def _sources_job(status: str, items: Tuple[str, ...], progress: Optional[Dict[str, Any]], *,
                 ended: Optional[str] = None, error: Optional[str] = None) -> Dict[str, Any]:
    urls = {"mondo": ["https://purl.obolibrary.org/obo/mondo.obo",
                      "https://purl.obolibrary.org/obo/mondo.owl"]}
    return {"job_id": SOURCES_JOB, "kind": "sources", "noun": "A source download",
            "resource": "data", "status": status, "started": "2026-11-29T07:45:00Z",
            "ended": ended, "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"sources_dir": "/srv/sources", "allowed_hosts": [],
                       "items": [{"role": role, "choice": "configured",
                                  "urls": urls.get(role, [f"https://x.test/{role}"])}
                                 for role in items]},
            "progress": progress, "after_publish": False}


def _build_job(status: str, digests: Mapping[str, str], *, progress=None, error=None,
               ended=None) -> Dict[str, Any]:
    return {"job_id": BUILD_JOB, "kind": "build", "noun": "A workspace build",
            "resource": "data", "status": status, "started": "2026-11-29T07:52:00Z",
            "ended": ended, "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"workspaces_root": "/srv/root/ws", "sources_dir": "/srv/src",
                       "files": {role: f"/srv/src/{role}/x" for role in digests},
                       "form": {"name": "hpo-2026-11", "sources": dict(digests),
                                "feature_dim": 128, "num_train": 2400, "num_val": 600,
                                "val_disease_fraction": 0.15, "sample_seed": 42}},
            "progress": progress, "after_publish": False}


def _slot(kind: str, job_id: str) -> List[Dict[str, Any]]:
    return [{"job_type": kind, "job_id": job_id, "status": "running", "resource": "data",
             "noun": "A workspace build" if kind == "build" else "A source download"}]


def runner_answers(state: str, world: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Any]]:
    """What the runner answers in `state`: the latest job of each kind, and the jobs that
    run (who holds the data slot)."""
    pair = ("mondo", "genes_to_phenotype")
    kept = {"level": "buildable", "reason": None}
    if state == "downloading":
        job = _sources_job("running", pair, {"stage": "receiving", "role": "mondo",
                                             "done": 23_400_000, "total": 53_400_000,
                                             "unit": "bytes", "items": {}})
        return {"sources": job}, _slot("sources", SOURCES_JOB)
    if state == "receiving":
        job = _sources_job("running", pair, {"stage": "receiving", "role": "genes_to_phenotype",
                                             "done": 12_100_000, "total": None, "unit": "bytes",
                                             "items": {"mondo": kept}})
        return {"sources": job}, _slot("sources", SOURCES_JOB)
    if state == "building":
        build = _build_job("running", world["digests"], progress={"stage": "loading",
                                                                  "role": "hpo"})
        return {"build": build}, _slot("build", BUILD_JOB)
    if state == "failed":
        sources = _sources_job("failed", pair, {"items": {
            "mondo": {"level": "format_ok", "size_bytes": 35_816_037,
                      "reason": LONG_DOWNLOAD_ERROR},
            "genes_to_phenotype": kept}}, ended=_now(), error="1 of 2 files not kept.")
        build = _build_job("failed", world["digests"],
                           progress={"stage": "writing", "refused": LONG_BUILD_REFUSED},
                           error=LONG_BUILD_ERROR, ended=_now())
        return {"sources": sources, "build": build}, []
    if state == "cancelled":
        sources = _sources_job("cancelled", pair, {"stage": "receiving", "role": "mondo",
                                                   "done": 23_400_000, "total": 53_400_000,
                                                   "items": {}}, ended=_now())
        build = _build_job("cancelled", world["digests"], progress={"stage": "loading",
                                                                    "role": "mondo"},
                           ended=_now())
        return {"sources": sources, "build": build}, []
    if state == "interrupted":
        sources = _sources_job("interrupted", pair, {"stage": "receiving", "role": "mondo",
                                                     "done": 1_200_000, "total": None,
                                                     "items": {}}, ended=_now())
        build = _build_job("interrupted", world["digests"], progress={"stage": "building"},
                           ended=_now())
        return {"sources": sources, "build": build}, []
    return {}, []


#: Which folders each state's settings name (key of `build_world`'s answer, or None: unset).
_FOLDERS = {
    "zero": {"SHEPHERD_SOURCES_DIR": None, "SHEPHERD_WORKSPACES_ROOT": None,
             "SHEPHERD_REGISTRY": None, "SHEPHERD_INTAKE_DIR": None},
    "empty": {"SHEPHERD_SOURCES_DIR": "sources_empty",
              "SHEPHERD_WORKSPACES_ROOT": "workspaces_empty",
              "SHEPHERD_REGISTRY": "registry_empty", "SHEPHERD_INTAKE_DIR": "intake"},
    "partial": {"SHEPHERD_SOURCES_DIR": "sources_partial", "SHEPHERD_WORKSPACES_ROOT": "workspaces",
                "SHEPHERD_REGISTRY": "registry", "SHEPHERD_INTAKE_DIR": "intake"},
}
_FOLDERS["downloading"] = _FOLDERS["receiving"] = _FOLDERS["partial"]
_FOLDERS["sending"] = _FOLDERS["sent"] = _FOLDERS["partial"]
for _state in ("building", "failed", "cancelled", "interrupted"):
    _FOLDERS[_state] = {**_FOLDERS["partial"], "SHEPHERD_SOURCES_DIR": "sources"}


@contextmanager
def use_state(state: str, world: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    """**The service in `state`** while the block runs: its settings name the state's folders
    (`SHEPHERD_DEPLOYMENT_MODE=M1`: D8 allows a request on this machine, refuses a
    forwarded one), the runner answers as `runner_answers` says, the served model reads the
    demo workspace (configured states), and in ``partial`` MONDO's saved address is not in
    effect yet. Yields what `views` needs of the state: in ``sent``, the receiver's answer
    for a MONDO file the real receiver staged in this process (``sent``), else nothing."""
    import pytest

    from src.api.services import data_locations
    from src.api.services.training_manager import training_manager
    from src.webui.components import datasets_page

    if state not in STATES:
        raise ValueError(f"no Datasets state {state!r}")
    jobs, running = runner_answers(state, world)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SHEPHERD_DEPLOYMENT_MODE", "M1")
        for name, key in _FOLDERS[state].items():
            if key is None:
                mp.delenv(name, raising=False)
            else:
                mp.setenv(name, str(world[key]))
        mp.setattr(training_manager, "last_job", lambda kind: jobs.get(kind))
        mp.setattr(training_manager, "running_jobs", lambda: list(running))
        mp.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
        serving = ({"initialized": True, "current_data_dir": str(world["demo"])}, None)
        mp.setattr(datasets_page, "read_status",
                   lambda: serving if state not in ("zero", "empty") else (None, "x"))
        if state == "partial":
            real = data_locations.source_settings_view

            def pending():
                found = dict(real())
                mondo = found["mondo"]
                found["mondo"] = mondo._replace(
                    saved=("https://mirror.example.org/obo/mondo.obo",), pending=True)
                return found

            mp.setattr(data_locations, "source_settings_view", pending)
        found: Dict[str, Any] = {}
        if state == "sent":
            from tests.fixtures.uploads import send

            staged = send("mondo", SENT_NAME, (SOURCE_FIXTURE / "mondo.obo").read_bytes())
            found["sent"] = {"upload_id": staged.upload_id, "kind": staged.kind,
                             "name": staged.name, "size_bytes": staged.size_bytes,
                             "sha256": staged.sha256}
        yield found


# ---------------------------------------------------------------------------
# What each state shows
# ---------------------------------------------------------------------------
_VIEW = "#shep-ds-view label:has(input[value='{}'])"
SOURCES = [{"click": _VIEW.format("sources")}, {"wait": "#shep-ds-src-main"}]
WORKSPACES = [{"click": _VIEW.format("workspaces")}, {"wait": "#shep-ds-ws-main"}]
EVALUATION = [{"click": _VIEW.format("evaluation")}, {"wait": "#shep-ds-ev-main"}]


def _role(role: str) -> List[Dict[str, Any]]:
    row = f'#shep-ds-src-table tr[data-key="{role}"]'
    return [{"click": f"{row} td:nth-child(2)"}, {"wait": f"{row}[aria-current]"}]


def _workspace(name: str) -> List[Dict[str, Any]]:
    row = f'#shep-ds-table tr[data-key="{name}"]'
    return [{"click": f"{row} td:first-child"}, {"wait": f"{row}[aria-current], {row}.shep-on"}]


#: The two-line warning (E5): Evaluation data's import form, a generated split previewed,
#: then its role changed, so the preview no longer matches the form.
STALE_PREVIEW = [
    *EVALUATION, {"click": "#shep-ds-ev-open"}, {"wait": "#shep-ds-ev-form"},
    {"click": "#shep-ds-ev-kind label:has(input[value='generated'])"},
    {"click": "#shep-ds-ev-role-pick label:has(input[value='val'])"},
    {"fill": "#shep-ds-ev-label input", "value": "gen-val-2"},
    {"click": "#shep-ds-ev-preview"}, {"wait": "#shep-ds-ev-preview-out", "text": "\\S"},
    {"click": "#shep-ds-ev-role-pick label:has(input[value='train'])"},
    {"wait": "#shep-ds-ev-preview-out .shep-ds-stale"}]


#: Add a file › This computer for MONDO (Sources' details), and its control.
_SEND = "#shep-ds-src-send-mondo"
THIS_COMPUTER = [{"click": "#shep-ds-src-from label:has(input[value='upload'])"},
                 {"wait": f"{_SEND}-choose"}]


def _sending(answer: Any, size: int) -> List[Dict[str, Any]]:
    """MONDO's file sent from this computer, the page's request to the receiver held
    (``answer`` "hold") or answered with ``answer`` (`browser.UI_WALK_JS`' ``uploads``)."""
    return [*SOURCES, *_role("mondo"), *THIS_COMPUTER, {"uploads": answer},
            {"send": f"{_SEND} .shep-intake-input", "name": SENT_NAME, "bytes": size}]


def views(state: str, *, read_only: bool,
          found: Optional[Mapping[str, Any]] = None) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """The views `state` changes, in walk order, each ``(tag, steps)``: the steps that reach
    it from the view the one before left. The page opens on Workspaces. `found`: what
    `use_state` yielded for the state (``sent``'s receiver answer)."""
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    if state in ("zero", "empty"):
        out = [("workspaces", []), ("sources", SOURCES), ("evaluation", EVALUATION)]
        if state == "empty" and not read_only:
            out.append(("sources-mondo", [*SOURCES, *_role("mondo")]))
    elif state == "partial":
        out = [("workspaces", []), ("served", _workspace(DEMO)),
               ("sources", [*SOURCES, *_role("mondo")]), ("evaluation", EVALUATION)]
        if not read_only:
            out += [("source-form", [*SOURCES, *_role("mondo"), {"click": "#shep-ds-src-change"},
                                     {"wait": "#shep-ds-src-form"}]),
                    ("build-form", [*WORKSPACES, {"click": "#shep-ds-new"},
                                    {"wait": "#shep-ds-build-panel"}]),
                    ("stale-preview", STALE_PREVIEW)]
    elif state in ("downloading", "receiving"):
        out = [("sources", SOURCES), ("workspaces", WORKSPACES)]
    elif state == "sending":
        out = [("sources", [*_sending("hold", 2_000_000),
                            {"wait": f'{_SEND} [data-act="cancel"]'}])]
    elif state == "sent":
        answer = {"status": 201, "body": dict((found or {}).get("sent") or {})}
        out = [("sources", [*_sending(answer, int(answer["body"].get("size_bytes") or 1)),
                            {"wait": f"{_SEND} .shep-intake-held"}])]
    else:
        out = [("workspaces", []), ("sources", [*SOURCES, *_role("mondo")])]
    return [(f"{state}-{tag}", steps) for tag, steps in out]


#: The windows a state's focus is walked at (A17: "Tab focus visible"): the owner's and the
#: display floor, each a stop of its own after the view's layout stops, its regions scrolled
#: back to their tops first (a focus walk scrolls a region to each control it reaches, and
#: the stops after it would measure that region scrolled, not as a reader first sees it).
FOCUS_SIZES = ((1850, 960), (1280, 720))


def state_stops(state: str, sizes: Tuple[Tuple[int, int], ...], *, read_only: bool,
                found: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    """The walk's stops for `state` (`browser.walk_ui`): each of its views (`views`) at each
    of `sizes`, the layout rules alone (the view's steps taken at its first stop, every
    region at its top), then its focus walked at `FOCUS_SIZES`."""
    stops: List[Dict[str, Any]] = []
    for tag, steps in views(state, read_only=read_only, found=found):
        for n, (w, h) in enumerate(sizes):
            stops.append({"size": [w, h], "page": "datasets", "tag": tag, "focus": False,
                          "act": [{"top": True}, *steps] if n == 0 else [{"top": True}]})
        stops += [{"size": [w, h], "page": "datasets", "tag": tag, "act": [{"top": True}]}
                  for w, h in FOCUS_SIZES]
    return stops


# ---------------------------------------------------------------------------
# Events asked as the browser asks them (A18, `served_page.ServedSession`)
# ---------------------------------------------------------------------------
def listener(demo: Any, name: str, output_id: Optional[str] = None) -> Any:
    """The listener of `demo` named `name` (of those whose outputs hold the element
    `output_id`, where two views share a name; one function wired to several events is the
    same listener for a join)."""
    found = [fn for fn in demo.fns.values() if fn.name == name and (
        output_id is None or any(getattr(o, "elem_id", None) == output_id for o in fn.outputs))]
    assert found and len({id(fn.fn) for fn in found}) == 1, (name, output_id, len(found))
    return found[0]


def clicked(demo: Any, elem_id: str) -> List[Any]:
    """The listeners a click on the element `elem_id` runs, in order: the one the click
    triggers, then each ``.then`` after it (the browser asks each once the one before it
    answered)."""
    block = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == elem_id)
    fns = list(demo.fns.values())
    out = [next(fn for fn in fns if any(t[0] == block._id and t[1] == "click" for t in fn.targets))]
    while True:
        after = [fn for fn in fns if fn.trigger_after == out[-1]._id]
        if not after:
            return out
        out.append(after[0])


def join_data(fn: Any, **values: Any) -> List[Any]:
    """A join's data for `fn`: None for every input (a State's value is the session's), and
    `values` by the inputs' elem_id."""
    data = [None] * len(fn.inputs)
    for i, block in enumerate(fn.inputs):
        if getattr(block, "elem_id", None) in values:
            data[i] = values[getattr(block, "elem_id")]
    return data


def drawn(browser: Any, event: str, fn: Any, elem_id: str) -> Any:
    """What the answered `event` of `fn` drew into the element `elem_id`."""
    out = browser.done[event]["output"]["data"]
    return out[fn.outputs.index(next(o for o in fn.outputs
                                     if getattr(o, "elem_id", None) == elem_id))]


__all__ = ["BUILD_JOB", "BUILT", "DEMO", "FOCUS_SIZES", "LONG_BUILD_ERROR", "LONG_BUILD_REFUSED", "LONG_DOWNLOAD_ERROR",
           "OPERATOR_STATES", "SENT_NAME", "SOURCES_JOB", "STATES", "THIS_COMPUTER", "build_world",
           "clicked", "drawn", "join_data", "listener", "runner_answers", "state_stops",
           "use_state", "views"]
