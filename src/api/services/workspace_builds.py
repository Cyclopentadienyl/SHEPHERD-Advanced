"""
Building a workspace: the service behind Datasets › Workspaces' Build workspace
==============================================================================
The Datasets round (T04; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.8). One **Build workspace** (and **Build again**) is one data job: the
build CLI (`scripts/build_knowledge_graph.py`) in the job runner's data slot
(`TrainingManager.start_data_job`), which builds through the one build
(`src.kg.workspace_build.build_workspace`) and publishes the workspace whole.

**The form** (`BuildForm`) names a new workspace, a ready file of each source
role by its digest in the source store, and the build's numbers. **One
function decides every problem that can be known before the build starts**
(`check_build_form`): the workspaces folder and the source files folder, the
name (the existing identifier rule, `src.evaluation.cohort.SPLIT_NAME`,
worded for a workspace, `name_problem`; it is not applied to existing names or
to CLI paths, but since DLU round 2 (2026-12-09) it is to a bare name the
build CLI's ``--workspace`` takes, which goes where this form's name goes,
`new_workspace_target`),
each chosen file (`server_lists.resolve_source`: kept, and checked as
buildable), and the build's own phase-one checks (`workspace_build`: the
feature width, the budgets, the fraction and the seed, each by the rule the
writer applies, `check_values`, said whatever the name and the folder are;
the name is free, `check_request`). The
page shows its answers beside the fields, and `start_build` refuses with the
same words. The budgets' minimums are known only once the graph is built:
the build refuses them then (`require_budget_coverage`), and nothing is
published; the form keeps its values, and after a refresh is refilled from the
job's record (`BuildForm.from_inputs`), so the user can build again.

**The snapshot is taken once, here** (INTERFACE_SPEC §2.1): both folders and
each file are resolved when the job is started, and the command line names the
source files folder and each file by its digest (``--sources-dir``,
``--source``: `build_job_args`, KG K01, 2026-12-20; until then each file's path
and ``--expect-sha256``), so the child reads no settings, resolves each file in
that folder by the one resolution and parses only the bytes that were chosen: a
file rewritten in place after it was chosen is refused. **They come from one reading of the
saved settings** (`training_manager.start_from_one_reading`; the review of
`88bbccd`, DS-R2, 2026-12-01): an Apply that lands while they are resolved
makes the runner refuse the start under its lock, and the build is resolved
again from the folders then applied, never from two (it read the folders, and
then each file's folder again, so it could take one file from the old source
files folder and the rest from the new, and publish under the old workspaces
folder an Apply had answered as replaced). The job's record keeps the form as
plain data and the workspaces root it was started against
(`INPUTS_WORKSPACES_ROOT`), which the runner's removal of the job's staging,
``<root>/.build-<job_id>``, reads.

Module: src/api/services/workspace_builds.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from src.api.services import server_lists
from src.api.services.training_manager import (
    INPUTS_WORKSPACES_ROOT,
    start_from_one_reading,
    training_manager,
)
from src.config import server_settings
from src.config.deployment_settings import KEY_WORKSPACES_ROOT
from src.config.kg_sources import ROLE_NAMES, SOURCE_ROLES

__all__ = ["BuildForm", "JOB_KIND", "build_job_args", "check_build_form", "name_problem",
           "new_workspace_target", "start_build"]

#: The runner's job type for a build (its `JOB_TYPES` row).
JOB_KIND = "build"
#: A workspace name, in words: the identifier rule of a cohort name
#: (`src.evaluation.cohort.SPLIT_NAME`), worded for a workspace.
NAME_RULE = ("A workspace name is 1 to 64 lowercase letters, digits, underscores, hyphens or "
             "dots, starting with a letter or a digit.")
#: The keys of a form's problems that are not its own fields: the folders.
WORKSPACES_ROOT, SOURCES_DIR = "workspaces_root", "sources_dir"


@dataclass(frozen=True)
class BuildForm:
    """What the build form says: the new workspace's `name`, a ready file of
    each source role by its SHA-256 in the source store (`sources`, role ->
    digest), and the build's numbers. Values are kept as given, so a form
    with a problem is still a form (`check_build_form` says what)."""

    name: str
    sources: Mapping[str, str] = field(default_factory=dict)
    feature_dim: int = 128
    num_train: Optional[int] = None
    num_val: Optional[int] = None
    val_disease_fraction: float = 0.15
    sample_seed: int = 42

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "BuildForm":
        """The form a build job recorded (its record's `inputs`, `start_build`),
        for **Build again** after a refresh: the values as they were
        submitted; a field the record does not hold keeps the form's default.
        Nothing is checked here (`check_build_form` does)."""
        recorded = inputs.get("form") if isinstance(inputs, Mapping) else None
        recorded = recorded if isinstance(recorded, Mapping) else {}
        sources = recorded.get("sources")
        values = {key: recorded[key] for key in ("name", "feature_dim", "num_train",
                                                 "num_val", "val_disease_fraction",
                                                 "sample_seed") if key in recorded}
        values.setdefault("name", "")
        values["sources"] = ({str(role): str(digest) for role, digest in sources.items()}
                             if isinstance(sources, Mapping) else {})
        return cls(**values)


def name_problem(name: Any) -> Optional[str]:
    """Why `name` cannot name a new workspace (`NAME_RULE`, the identifier
    rule of a cohort name, `src.evaluation.cohort.SPLIT_NAME`), or None."""
    from src.evaluation.cohort import SPLIT_NAME

    if not isinstance(name, str) or not SPLIT_NAME.fullmatch(name):
        return f"{str(name)[:80]!r} is not a workspace name. {NAME_RULE}"
    return None


def new_workspace_target(name: Any, environ: Optional[Mapping[str, str]] = None) -> Path:
    """**Where a new workspace named `name` is built**: under that name in the
    workspaces folder in effect (`server_settings.workspaces_root`: the
    SHEPHERD_WORKSPACES_ROOT variable, else the folder saved in Settings ›
    Data locations), `name` held to `NAME_RULE` -- the rule Build workspace
    applies (`_resolved`), and the one `scripts/build_knowledge_graph.py
    --workspace NAME` applies to a bare name (DLU round 2, 2026-12-09). The
    build's own check refuses a name something already holds.

    Raises:
        server_lists.ServerListRefused: no workspaces folder is in effect (or
            the one set is refused), or `name` is not a workspace name.
    """
    setting = server_settings.workspaces_root(environ)
    if not setting.available:
        raise server_lists.ServerListRefused(setting.problem)
    problem = name_problem(name)
    if problem is not None:
        raise server_lists.ServerListRefused(problem)
    return Path(setting.value) / name


def _folder(setting: Any, key: str, problems: Dict[str, str]) -> Optional[Path]:
    if not setting.available:
        problems[key] = setting.problem
        return None
    return Path(setting.value)


def _resolved(form: BuildForm, environ: Optional[Mapping[str, str]],
              names: Optional[Mapping[str, str]] = None) -> tuple:
    """`check_build_form`'s work: the problems (each number named as `names`
    names it), and what was resolved for a start (the workspaces root, the
    sources root, the build request)."""
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import (SourceInput, WorkspaceBuildRequest, check_request,
                                        check_values)

    problems: Dict[str, str] = {}
    root = _folder(server_settings.workspaces_root(environ), WORKSPACES_ROOT, problems)
    sources_root = _folder(server_settings.sources_directory(environ), SOURCES_DIR, problems)
    named = name_problem(form.name)
    if named is not None:
        problems["name"] = named
    chosen: Dict[str, SourceInput] = {}
    for role in SOURCE_ROLES:
        digest = form.sources.get(role) if isinstance(form.sources, Mapping) else None
        if not digest:
            problems[role] = f"Choose a ready {ROLE_NAMES[role]} file."
            continue
        if sources_root is None:
            continue
        try:
            # In the one folder this reading resolved (K01's one resolution, D1.2):
            # the folder read above, never a second reading of the settings.
            path = server_lists.resolve_source(role, digest, environ=environ, root=sources_root)
        except server_lists.ServerListRefused as exc:
            # The store's facts, then each of its steps (`ServerListRefused.steps`; 2026-12-21:
            # a full stop of its own after them said "…then try again..").
            problems[role] = f"{ROLE_NAMES[role]}: {exc.sentences()}"
            continue
        chosen[role] = SourceInput(Path(path), digest)
    extra = sorted(str(role) for role in (form.sources or {}) if role not in SOURCE_ROLES)
    if extra:
        problems["sources"] = f"{', '.join(extra)} is not a source role."
    samples = SampleBudget(num_train=form.num_train, num_val=form.num_val,
                           val_disease_fraction=form.val_disease_fraction, seed=form.sample_seed)
    # **The numbers need no target**, so they are said whatever the name and
    # the folder are (review of wt/build, BUILD-R3, 2026-11-29: a bad name or
    # no workspaces folder hid them until it was fixed).
    for key, words in check_values(form.feature_dim, samples, names).items():
        problems.setdefault(key, words)
    request = None
    if root is not None and "name" not in problems:
        request = WorkspaceBuildRequest(target=root / form.name, sources=chosen,
                                        feature_dim=form.feature_dim, samples=samples,
                                        names=dict(names or {}))
        for key, words in check_request(request).items():
            problems.setdefault(key, words)
    return problems, root, sources_root, request


def check_build_form(form: BuildForm, environ: Optional[Mapping[str, str]] = None, *,
                     names: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**Every problem of `form` that can be known before the build starts**,
    field -> words; {} when it can start. Keys: ``name``, ``feature_dim``,
    ``num_train``, ``num_val``, ``val_disease_fraction``, ``sample_seed``,
    each source role, and the folders it needs (``workspaces_root``,
    ``sources_dir``). A number's words name it as `names` does (the Datasets
    page's labels), else by its field (``num_train``): the rule's words, the
    surface's name (`workspace_build.check_values`). Reads stats and the
    store's small receipts; hashes nothing (the build compares the bytes it
    parses with each digest)."""
    return _resolved(form, environ, names)[0]


def _form_inputs(form: BuildForm) -> Dict[str, Any]:
    """The form as plain data, as the job's record keeps it (`from_inputs`)."""
    return {"name": form.name, "sources": dict(form.sources), "feature_dim": form.feature_dim,
            "num_train": form.num_train, "num_val": form.num_val,
            "val_disease_fraction": form.val_disease_fraction, "sample_seed": form.sample_seed}


def _refused(error: str, problems: Mapping[str, str]) -> Dict[str, Any]:
    return {"success": False, "job_id": None, "status": "idle", "error": error,
            "problems": dict(problems)}


def start_build(form: BuildForm, *, names: Optional[Mapping[str, str]] = None
                ) -> Dict[str, Any]:
    """**Build workspace** (and **Build again**): check `form`
    (`check_build_form`), resolve each chosen file once, and start the build
    job (`TrainingManager.start_data_job`), which owns its staging,
    ``<workspaces root>/.build-<job_id>``. Returns the runner's ``{"success",
    "job_id", "status", "error"}``; a form with a problem starts nothing and
    answers with ``problems`` (field -> words) beside the error, each number
    named as `names` names it (`check_build_form`). The job's child names a
    number by its field, and reports which fields its refusal is about in its
    progress (``refused``), for the page to name by its labels. Every folder
    and file comes from one reading of the settings, and an Apply made while
    they are resolved has the build resolved again
    (`training_manager.start_from_one_reading`)."""
    return start_from_one_reading(lambda: _start_build(form, names))


def build_job_args(target: Path, sources_root: Path, digests: Mapping[str, str],
                   form: BuildForm) -> list[str]:
    """**The build job's arguments, one list for the service and the probe** (KG
    K01, BACKLOG 123, 2026-12-20; the K01-K03 design, D1.2): ``--workspace``
    `target`, ``--sources-dir`` `sources_root` (the folder this reading
    resolved), ``--source ROLE=SHA256`` for each role's chosen digest
    (`digests`), and the form's numbers. The child resolves each file in that
    folder through the one resolution (`server_lists.resolve_source_entry`) and
    compares the bytes it parses with the digest, so a file changed after it was
    chosen is refused; the build record says each was named ``store``, with its
    receipts. The runner appends the job's id and progress file. The deployment
    probe's phase K builds with the same list (`scripts/probe_deployment.py`).
    *Until then the job named each file by its path and ``--expect-sha256``, and
    the probe kept a copy of that list.*"""
    args = ["--workspace", str(target), "--sources-dir", str(sources_root)]
    for role in SOURCE_ROLES:
        args += ["--source", f"{role}={digests[role]}"]
    return [*args, "--feature-dim", str(form.feature_dim), "--generate-samples",
            "--num-train", str(form.num_train), "--num-val", str(form.num_val),
            "--val-disease-fraction", repr(float(form.val_disease_fraction)),
            "--sample-seed", str(form.sample_seed)]


def _start_build(form: BuildForm, names: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """`start_build` from the one reading it holds."""
    problems, root, sources_root, request = _resolved(form, None, names)
    if problems:
        return _refused(" ".join(problems.values()) + " Nothing was started.", problems)
    job_id = training_manager.new_job_id(JOB_KIND)
    args = build_job_args(request.target, sources_root,
                          {role: request.sources[role].expect_sha256 for role in SOURCE_ROLES},
                          form)
    inputs = {INPUTS_WORKSPACES_ROOT: str(root), "sources_dir": str(sources_root),
              "form": _form_inputs(form),
              "files": {role: str(request.sources[role].path) for role in SOURCE_ROLES}}
    staging = root / f".build-{job_id}"
    # The workspaces folder kept apart in this reading (the write rule): the new
    # workspace lies inside it, so its place is the folder's own decision.
    return training_manager.start_data_job(JOB_KIND, job_id=job_id, args=args, inputs=inputs,
                                           owned_paths=[staging],
                                           folders={KEY_WORKSPACES_ROOT: root})
