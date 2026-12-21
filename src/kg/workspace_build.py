"""
Building a workspace from its four source files, and publishing it whole
========================================================================
The one build (the Datasets round, 2026-11-29; INTERFACE_SPEC §2.8, C11, C13).
It used to be the body of `scripts/build_knowledge_graph.py`, which `src` may
not import; it moved here unchanged in what it builds, so the CLI, a
Datasets › Workspaces build (the runner's ``build`` job, which runs that CLI)
and the deployment probe run one sequence, and no copy of it remains. The
script is now a thin entry: it turns its flags into a `WorkspaceBuildRequest`
and calls `build_workspace`.

**The order inside `build_workspace`:**

1. The phase-one checks, before anything is read (`check_request`): the
   target is absent, the feature width, the sample budgets, the validation
   fraction and the seed are in their domains (each by its own rule, never a
   copy), and each annotation file is there.
2. A staging directory beside the target, ``<parent>/.build-<job_id>`` (or
   ``.build-<pid>-<8 hex>`` by hand), made with ``mkdir(exist_ok=False)``: a
   hidden name, so no workspace lister shows it (`write_and_publish`, the
   one staged publish, which the demo's producer uses too).
3. MONDO, then HPO, chosen (`select_and_load`: an explicit path, else the one
   candidate under the configured roots, else the CLI's own download into the
   ontology cache) and loaded with the role check; each digest is checked
   against the one chosen (`SourceInput.expect_sha256`).
4. The two annotation files, read once and parsed from that read
   (`HPOAnnotationParser.last_reads`), their digests checked the same way;
   a file the parse refuses has its digest checked first, so a file changed
   after it was chosen is said as that (`_parse_annotations`).
5. The graph, in the builder's order as before (MONDO, HPO, then the
   annotations), so the same files give the same graph and fingerprint.
6. `write_workspace` into the staging directory, unchanged.
7. The whole check of what was written: the caller's `verify`
   (`src.evaluation.workspace_check.verify_workspace`, which sits above this
   layer) for a sampled build, `verify_graph_only` for a graph export.
8. The parent check of a job's child (`JobProgress.check_parent`), then
   `src.utils.file_modes.publish_directory`: one rename that never replaces
   anything at the target's name.
9. The stage `PUBLISHED`.

**Nothing is published unless it is whole and checked.** Any exception (a
cancel's SIGINT and an orphaned job's `JobOrphaned` among them) before the
publish removes the staging directory, so a failure never leaves a half
workspace under its final name; a name taken by the time of the publish is
refused, nothing replaced. A disk that fills is a refusal with its own words.

**What a refusal says** (`BuildRefused`): its words, for an operator, and a
`reason` from `REFUSAL_REASONS` (and, for the phase-one checks, the field each
problem is about), so a page or a report can say which without reading the
words. The ontology selection's own refusals (an ambiguous root, a role
mismatch, imports, a fetch) keep their types (`src.ontology`), as before.

**A read of an input the system refuses** (K01 part 2, fix round 2, P1-1 and the
cross-layer step's XL-4; BACKLOG 123, 2026-12-21) is a refusal at the one place
the build reads its inputs (`_read_input`: an ontology's load, an annotation
file's parse): the file named by its role, N3's class words and the
administrator's step (`src.config.system_refusals`), its reason the read's class
(`source_store.READ_REFUSED`), the exception logged once for the service log
(`logger.SAID`). Until then the loader's open, its descriptor's duplicate and the
annotation parser's read raised the system's `OSError`, so the command ended with
Python's traceback carrying the system's text and the file's path, and a job's
record and the build form said "An unexpected error … Ref: PermissionError".

**Every other call on the inputs' paths** (K01 part 2, fix round 4, the fourth
probe's E, F, G and H; BACKLOG 123, 2026-12-21) is said the same way, at its step:
an annotation file's check in phase one (`check_request`: "cannot be checked"), and
the ontology selection's checks, listings and reads, the loader's check and its
download's check of the cache, typed by the resolver
(`resolver.OntologyReadRefusedError`) and said at the one boundary (`_selected`): a
folder searched ("cannot be listed", "cannot be checked") and a file beside the
slot's are named by their names, never by a path.

Module: src/kg/workspace_build.py
"""
from __future__ import annotations

import errno
import logging
import os
import re
import secrets
import shutil
import signal
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Mapping, NamedTuple, Optional,
                    Sequence, Tuple, TypeVar)

from src.config.kg_sources import ANNOTATION_ROLES, ONTOLOGY_ROLES, SOURCE_ROLES
from src.core.types import DataSource, NodeType
from src.data_sources.hpo_annotations import AnnotationFormatError, HPOAnnotationParser
from src.kg.builder import KGBuilderConfig, KnowledgeGraphBuilder
from src.kg.source_store import READ_REFUSED
from src.kg.workspace import SampleBudget, WorkspaceRefusal, WorkspaceWrite, write_workspace
from src.ontology.loader import OntologyLoader
from src.utils.file_modes import publish_directory

if TYPE_CHECKING:
    from src.utils.job_progress import JobProgress

logger = logging.getLogger(__name__)

T = TypeVar("T")

__all__ = [
    "BuildRefused",
    "MIN_FREE_BYTES",
    "NUMBER_FIELDS",
    "REFUSAL_REASONS",
    "STAGING_PREFIX",
    "SourceInput",
    "WorkspaceBuildRequest",
    "WorkspaceBuildResult",
    "build_workspace",
    "check_request",
    "check_values",
    "field_words",
    "hold_cancel",
    "hpo_trio",
    "named_by",
    "select_and_load",
    "sources_section",
    "verify_graph_only",
    "write_and_publish",
]

# The roles loaded as ontologies and read as annotation files, in the order a
# build takes them, are the one definition's (`src.config.kg_sources`:
# `ONTOLOGY_ROLES`, `ANNOTATION_ROLES`), imported above, not a copy.
#: The least free space a build starts with (INTERFACE_SPEC §4.2): there is no
#: measured workspace size, so no tighter number is invented; a disk that
#: fills while writing is refused on its own (`no_space`).
MIN_FREE_BYTES = 10 ** 9
#: A build's staging directory is named with this, so it is hidden from every
#: workspace lister (`server_lists`), and a job's is ``.build-<job_id>``.
STAGING_PREFIX = ".build-"
#: Why a build was refused (`BuildRefused.reason`): an input out of its domain
#: (a budget, the feature width, the fraction, the seed, a budget too small
#: for its allocation), the target's name taken (before or at the publish), a
#: source file that is not there or not usable as its role, an ontology the
#: loader could not identify, a file whose bytes are not the ones chosen, a
#: disk without room, and a place the write rule refuses (`kept_apart`: it
#: overlaps a folder the workspaces folder is kept apart from; 2026-12-16).
REFUSAL_REASONS: Tuple[str, ...] = (
    "invalid_input", "name_taken", "missing_source", "unusable_source",
    "unidentified_source", "digest_mismatch", "no_space", "kept_apart",
    # A read of an input the system refused, by its class (`_read_refused`; N3's codes).
    *READ_REFUSED.values(),
)

_DIGEST = re.compile(r"[0-9a-f]{64}")
#: A staging name: hidden, one plain component.
_STAGING_NAME = re.compile(r"\.[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
#: How a sentence names each role's file.
_ROLE_WORDS = {
    "mondo": "MONDO ontology", "hpo": "HPO ontology",
    "phenotype_hpoa": "disease annotation file (phenotype.hpoa)",
    "genes_to_phenotype": "gene annotation file (genes_to_phenotype.txt)",
}


class BuildRefused(Exception):
    """A build that will not go on, in words for an operator; nothing was
    published and the build's staging is removed.

    Attributes:
        reason: one of `REFUSAL_REASONS`.
        problems: for the phase-one checks, each field's own problem
            (`check_request`), and for a budget too small for its
            allocation, that budget's; empty otherwise. Each names its field
            as the request does (`WorkspaceBuildRequest.names`).
        fields: **which number fields the refusal is about**, each with the
            words after its name (`NUMBER_FIELDS`), so a surface that names
            them otherwise says them in its own words (`field_words`: the
            Datasets page's labels, read back from a job's progress).
    """

    def __init__(self, words: str, *, reason: str,
                 problems: Optional[Mapping[str, str]] = None,
                 fields: Optional[Mapping[str, str]] = None) -> None:
        # The reasons are a closed set a caller compares against (the probe's
        # phase F reads ``name_taken``): one outside it is this module's error.
        # *A22 audit (2026-11-30): the set had no reader.*
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"{reason!r} is not a build refusal reason "
                             f"({', '.join(REFUSAL_REASONS)})")
        super().__init__(words)
        self.reason = reason
        self.problems = dict(problems or {})
        self.fields = dict(fields or {})


@dataclass(frozen=True)
class SourceInput:
    """One source file a build reads: its path, and the SHA-256 it was chosen
    by (a Datasets build names each file by its digest in the source store),
    which the bytes the build parses must have; None checks nothing.

    **An ontology role's path may be None** (the CLI only): the build then
    chooses the file itself (`select_and_load`: the one candidate under the
    roots or in the cache, else its download), and the expected digest, if
    one is given, is checked on the file it took. *Review of wt/build
    (BUILD-R1, 2026-11-29): an expectation for a role with no path was
    dropped, so the file the selection took was built whatever its bytes.*
    An annotation role always has a path.

    **How the file was named, and what its receipts said** (KG K01, BACKLOG
    123, 2026-12-20; the K01-K03 design, D1.3): `named_by` is one of
    `artifacts.NAMED_BY` (``store``: a stored file by its digest; ``path``;
    ``external_dir``; ``found``), None to take it from the path (``path`` when
    there is one, ``found`` for an ontology the build chooses); `receipts` are a
    stored file's receipts as plain data, each with its file's ``name``
    (oldest first), which the build record's ``sources`` section keeps the facts
    of (`artifacts.BUILD_RECEIPT_FACTS`)."""

    path: Optional[Path]
    expect_sha256: Optional[str] = None
    named_by: str | None = None
    receipts: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class WorkspaceBuildRequest:
    """What one build makes, resolved by its caller once.

    Attributes:
        target: ``<parent>/<name>``, which must not exist; the build publishes
            there whole or not at all.
        sources: role -> `SourceInput`. A Datasets build names all four; the
            CLI may leave ``mondo`` and ``hpo`` to the configured roots or a
            download (`select_and_load`): no entry, or one with no path that
            carries the digest the file must have. Both annotation roles are
            required, by path.
        feature_dim: the width of the node features.
        samples: the cohort budgets, the validation fraction and the seed
            (`SampleBudget`); None for a graph export (the CLI only), which is
            not a trainable workspace.
        ontology_cache_dir: the CLI's ontology cache (a root, and where its
            download goes); None for the default.
        force_download: the CLI's ``--force-download``; refused with an
            explicit ontology path.
        staging_name: ``.build-<job_id>`` for a job; None for
            ``.build-<pid>-<8 hex>``.
        names: how this build's refusals name each number field
            (`NUMBER_FIELDS`): the CLI's flags for a run by hand; a field
            not named here is said by its own name (a Datasets build's
            child, whose page names it by its label from the refusal's
            `BuildRefused.fields`). *T08 (2026-11-30): ``train_label`` /
            ``val_label`` named the two budgets of the coverage refusal only,
            and every other number's words named the library's parameter
            (``val_fraction``, ``seed``) whatever the caller called it.*

    *Review of wt/build (BUILD-R7, 2026-11-29):* the ``settings`` snapshot
    of INTERFACE_SPEC §2.8 is gone: no caller had one to give (a Datasets
    build names all four files and reads no settings; the CLI's one loader
    reads them once, `OntologyLoader.settings`).
    """

    target: Path
    sources: Mapping[str, SourceInput] = field(default_factory=dict)
    feature_dim: int = 128
    samples: Optional[SampleBudget] = None
    ontology_cache_dir: Optional[Path] = None
    force_download: bool = False
    staging_name: Optional[str] = None
    names: Mapping[str, str] = field(default_factory=dict)


class WorkspaceBuildResult(NamedTuple):
    """What one build published: where, what the writer wrote (its digests,
    cohorts and manifest), the source entries its record holds, the graph's
    statistics, the file each ontology was loaded from (the rebuild command
    the CLI prints names them), how long it took, and the build record's
    ``sources`` section (`build_sources`: how each file was named; K01,
    2026-12-20), which a graph export computes too and has no record for."""

    target: Path
    written: WorkspaceWrite
    sources: Tuple[Dict[str, Any], ...]
    statistics: Dict[str, Any]
    ontology_paths: Dict[str, Optional[Path]]
    seconds: float
    build_sources: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Phase one
# ---------------------------------------------------------------------------
def _sentence(text: Any) -> str:
    text = str(text).strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _problem(check: Callable[[], Any]) -> Optional[str]:
    try:
        check()
    except ValueError as exc:
        return _sentence(exc)
    return None


#: The build's number fields, in the order a form shows them: each refusal of one
#: names it (`WorkspaceBuildRequest.names`), and `BuildRefused.fields` carries which.
NUMBER_FIELDS: Tuple[str, ...] = ("num_train", "num_val", "val_disease_fraction",
                                  "sample_seed", "feature_dim")


def field_words(fields: Mapping[str, str], names: Mapping[str, str]) -> Dict[str, str]:
    """**A refusal's number fields in a surface's words**: each field of `fields`
    (`BuildRefused.fields`: the words after its name) named as `names` names it (the
    Datasets page's labels, the CLI's flags), else by its own name, in `NUMBER_FIELDS`'
    order. The words are the rule's; only the name is the surface's."""
    order = {key: place for place, key in enumerate(NUMBER_FIELDS)}
    return {key: f"{names.get(key, key)}{fields[key]}"
            for key in sorted(fields, key=lambda key: order.get(key, len(order)))}


def check_values(feature_dim: Any, samples: Optional[SampleBudget],
                 names: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**The build's numbers, checked**: the feature width and, for a sampled
    build, the two budgets, the validation fraction and the seed, each by the
    rule the writer and the allocator apply later (`validate_feature_dim`,
    `validate_sample_budgets`, `validate_val_fraction`,
    `validate_allocation_seed`), never a copy. Field -> words, each naming its
    field as `names` does (the Datasets page's labels, the CLI's flags; else the
    field's own name, `NUMBER_FIELDS`); {} when all are in their domains. They
    need no target, so the Datasets form
    (`src.api.services.workspace_builds.check_build_form`) says them whatever
    its name and folder are; `check_request` runs them for every build.
    *Review of wt/build (BUILD-R3, 2026-11-29): they ran only inside
    `check_request`, so a bad name or a missing workspaces folder hid
    them.* *T08 (2026-11-30): the words named the library's parameters
    (``num_train``, ``val_fraction``, ``seed``) on every surface.*"""
    from src.kg.disease_allocation import validate_allocation_seed, validate_val_fraction
    from src.kg.graph import validate_feature_dim
    from src.kg.sample_generator import validate_sample_budgets

    def name(key: str) -> str:
        return (names or {}).get(key, key)

    checks: List[Tuple[str, Callable[[], Any]]] = []
    if samples is not None:
        checks += [
            ("num_train", lambda: validate_sample_budgets(
                samples.num_train, 0, names=(name("num_train"), name("num_val")))),
            ("num_val", lambda: validate_sample_budgets(
                0, samples.num_val, names=(name("num_train"), name("num_val")))),
            ("val_disease_fraction", lambda: validate_val_fraction(
                samples.val_disease_fraction, name=name("val_disease_fraction"))),
            ("sample_seed", lambda: validate_allocation_seed(samples.seed,
                                                             name=name("sample_seed"))),
        ]
    checks.append(("feature_dim", lambda: validate_feature_dim(feature_dim,
                                                               name=name("feature_dim"))))
    problems: Dict[str, str] = {}
    for key, check in checks:
        found = _problem(check)
        if found:
            problems[key] = found
    return problems


def _value_fields(feature_dim: Any, samples: Optional[SampleBudget]) -> Dict[str, str]:
    """`check_values`' problems as `BuildRefused.fields`: the words after each name
    (each rule's words begin with the name, then a space)."""
    return {key: f" {words}" for key, words
            in check_values(feature_dim, samples, dict.fromkeys(NUMBER_FIELDS, "")).items()}


class _Problems(dict[str, str]):
    """`check_request`'s problems, and, apart from the words, the class of each annotation
    file's check the system refused (`refused`: role -> `system_refusals` class), for the
    build's refusal reason (`_phase_one_refusal`)."""

    def __init__(self) -> None:
        super().__init__()
        self.refused: dict[str, str] = {}


def check_request(request: WorkspaceBuildRequest) -> Dict[str, str]:
    """**The phase-one checks**, each field's own problem in words, or {} when
    a build can start: nothing is read but a stat of the target and of each
    annotation file. The numbers are `check_values`; with them, the target
    and the sources. So the Datasets form
    (`src.api.services.workspace_builds.check_build_form`), the runner's
    start and the CLI give the same words.

    Keys: ``name`` (the target is taken), ``staging_name``, ``feature_dim``,
    ``num_train``, ``num_val``, ``val_disease_fraction``, ``sample_seed``,
    and a role for a source problem (``sources`` for a role that is not
    one).

    **An annotation file whose check the system refuses** (K01 part 2, fix round 4, the
    fourth probe's F; BACKLOG 123, 2026-12-21) is its role's problem by N3's class: "The gene
    annotation file (genes_to_phenotype.txt) cannot be checked (permission to check it is
    denied). Ask the administrator to check the file's permissions, then try again." (the
    exception logged once, marked as said), the build's refusal reason that class's
    (`_phase_one_refusal`). Until then the check raised the system's error out of the build's
    phase one (the command's traceback) and out of the service's form check.
    """
    from src.config import system_refusals

    problems = _Problems()
    target = Path(request.target)
    if os.path.lexists(target):
        problems["name"] = (
            f"{target} is already there, and a build never replaces anything: a workspace "
            "is published whole under a name nothing holds, or not at all. Choose another "
            "name, or move it away if it is not wanted.")
    name = request.staging_name
    if name is not None and (not isinstance(name, str) or not _STAGING_NAME.fullmatch(name)
                             or name == target.name):
        problems["staging_name"] = (f"{str(name)[:80]!r} is not a staging name: one hidden "
                                    "plain name beside the target.")
    problems.update(check_values(request.feature_dim, request.samples, request.names))
    unknown = sorted(str(role) for role in request.sources if role not in SOURCE_ROLES)
    if unknown:
        problems["sources"] = (f"{', '.join(unknown)} is not a source role "
                               f"({', '.join(SOURCE_ROLES)}).")
    for role, given in request.sources.items():
        if role in SOURCE_ROLES and given.expect_sha256 is not None and not (
                isinstance(given.expect_sha256, str) and _DIGEST.fullmatch(given.expect_sha256)):
            problems[role] = (f"{str(given.expect_sha256)[:80]!r} is not a SHA-256 digest, so "
                              f"it cannot name the {_ROLE_WORDS[role]}.")
    for role in ANNOTATION_ROLES:
        if role in problems:
            continue
        given = request.sources.get(role)
        if given is None or given.path is None:
            problems[role] = f"No {_ROLE_WORDS[role]} is given; a build reads one."
            continue
        try:
            present = Path(given.path).is_file()
        except OSError as exc:
            if exc.errno is None:
                raise
            problems[role], problems.refused[role] = _refused_said(
                role, given.path, exc, verb=system_refusals.CHECK)
            continue
        if not present:
            problems[role] = (f"{given.path} was not found: the {_ROLE_WORDS[role]} this build "
                              f"reads. {_where_to_get(role)}")
    return problems


#: Where the deployment guide says how a source file is kept and named (DLU
#: round 2, 2026-12-09: the refusal pointed at data/external/README.md, which
#: only a checkout has and which describes a folder nothing reads unless named).
SOURCES_GUIDE = ('deployment guide §4.12, "One set of data locations for every entry '
                 'point"')


def _where_to_get(role: str) -> str:
    """Where a missing source file can be had, and how a build names it: the
    one list of sources (`DEFAULT_ONTOLOGY_SOURCES`), which Datasets › Sources
    gets from too, by its one lookup (`src.ontology.settings.built_in_address`,
    which the loader's own refusal uses too); the source files folder it is
    kept in, which a build names it in by ``--source ROLE=SHA256``; or its
    path flag, and for an annotation file the folder holding it
    (``--external-dir``); then where the guide says so (`SOURCES_GUIDE`)."""
    from src.ontology.settings import built_in_address

    url = built_in_address(role)
    where = f" from {url}" if url else ""
    folder = " or the folder holding it (--external-dir)" if role in ANNOTATION_ROLES else ""
    return (f"Get it in Datasets › Sources, which keeps it in the source files folder, where a "
            f"build names it by --source {role}=<sha256>; or download it{where} and name it by "
            f"--{role.replace('_', '-')}-path{folder}. See the {SOURCES_GUIDE}.")


def _phase_one_refusal(problems: Mapping[str, str], request: WorkspaceBuildRequest
                       ) -> BuildRefused:
    refused = list(getattr(problems, "refused", {}).values())
    reason = "name_taken" if "name" in problems else (
        (READ_REFUSED[refused[0]] if refused else "missing_source")
        if set(problems) <= set(ANNOTATION_ROLES) else "invalid_input")
    return BuildRefused(" ".join(problems.values()) + " Nothing was written.",
                        reason=reason, problems=problems,
                        fields=_value_fields(request.feature_dim, request.samples))


def _require_free_space(directory: Path, need_bytes: int = 0) -> None:
    """Refuse (`BuildRefused`, ``no_space``) unless the disk holding
    `directory` has `need_bytes` free and `MIN_FREE_BYTES` beyond them. A
    build has no measured size and passes 0, so its rule and words are as
    before; a package import passes the bytes it copies there
    (`docs/working/packages/SPEC.md` D.3, the package round, 2026-12-01)."""
    probe = Path(directory)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if free >= need_bytes + MIN_FREE_BYTES:
        return
    if need_bytes <= 0:
        raise BuildRefused(
            f"{probe} has {free / 1e9:.2f} GB free, and a build starts only with at least "
            f"{MIN_FREE_BYTES / 1e9:.0f} GB free. Free some space and build again. Nothing was "
            "read or written.", reason="no_space")
    raise BuildRefused(
        f"{probe} has {free / 1e9:.2f} GB free, and {need_bytes / 1e9:.2f} GB is to be written "
        f"there with {MIN_FREE_BYTES / 1e9:.0f} GB kept free beyond it. Free some space and try "
        "again. Nothing was read or written.", reason="no_space")


# ---------------------------------------------------------------------------
# Selection (moved from scripts/build_knowledge_graph.py)
# ---------------------------------------------------------------------------
def select_and_load(loader: Any, ontology: str, explicit_path: Any, cache_dir: Any,
                    force_download: bool) -> Any:
    """One ontology, chosen then loaded. **`PLAN_ONTOLOGY_PHASE2.md` §3.1.**

    The precedence table, in order:

    ==========================================  =============================
    Given                                       Taken
    ==========================================  =============================
    an explicit path                            that file; missing refuses
    no path, exactly one candidate              that file
    no path, more than one candidate            refuse, listing them
    no path, none, a source configured          download
    no path, none, no source                    refuse with the manual hints
    ==========================================  =============================

    **`--force-download` with an explicit path refuses.** Naming a file and
    demanding a fresh download are two different instructions, and the shape
    this must not take is a flag that survives in the signature while the
    resolver returns before anything reads it — a control that looks live and
    is not, which is the defect `_require_supported_version` was added for on
    the `version` argument.

    **An explicit path reads no settings** (the Datasets round, 2026-11-29):
    no root is searched for it, so the configured roots are not read, and a
    build that names every file (a Datasets build always does) reads no
    settings at all. Otherwise the roots are the loader's settings
    (`OntologyLoader.settings`, read there once per loader, so once per
    build) and its cache; the download is the loader's own
    (`OntologyLoader.fetch_ontology`, into the cache, with no receipt): the
    CLI's automation path.

    The role check runs inside `load`, so a file that is not the ontology this
    slot asked for stops the build here rather than producing a workspace with
    an entire node type missing. **A read of the file named or found that the
    system refuses** is the build's refusal by its class (`_read_input`; K01
    part 2, fix round 2, P1-1), its identity scan's included (`_selected`; fix
    round 3, the third probe's A and B: a found file so refused is never passed
    over for another or a download). *Fix round 4 (the fourth probe's E, F, G and
    H, 2026-12-21):* so is every other refusal the resolver types on the way
    (`_selected` holds the whole step): a folder searched whose check or listing is
    refused, any refused file in it whatever its name, a symlink loop, the named
    file's check, the loader's check, and the download's check of its cache and
    targets before anything is fetched. The download's writes are the download's
    (`OntologyLoader.fetch_ontology`). *Fix round 5 (the fifth probe's F2, F3 and F6,
    2026-12-21):* those writes too (the cache's folder made, a staging file created, the
    verified file renamed into place: `resolver.checked_write`), and a folder searched that is
    a symlink loop; a build chooses both slots before either is fetched (`_build_into`).

    Moved from the script (`_select_and_load`) with its callers: the build
    (`build_workspace`) and the deployment probe's download phase.
    """
    from src.ontology.resolver import OntologyResolutionError

    # **Typed errors, not SystemExit.** This is also called as a function —
    # `scripts/probe_deployment.py` does — and SystemExit is not an Exception:
    # a refusal here went straight past the probe's handler, ended the process
    # and lost the whole report. Only the CLI's `main` turns these into an
    # exit status.
    if explicit_path is not None and force_download:
        raise OntologyResolutionError(
            f"--{ontology}-path names a file and --force-download asks for a "
            "fresh copy; those are two different instructions and this build "
            "will not guess which one you meant. Drop one of them."
        )
    return _selected(ontology, lambda: _chosen_and_loaded(loader, ontology, explicit_path,
                                                          cache_dir, force_download))


def _chosen_and_loaded(loader: Any, ontology: str, explicit_path: Any, cache_dir: Any,
                       force_download: bool) -> Any:
    """`select_and_load`'s step inside its boundary (`_selected`): the file chosen (`_chosen`),
    then loaded or fetched (`_loaded`)."""
    candidate = _chosen(loader, ontology, explicit_path, cache_dir, force_download)
    return _loaded(loader, ontology, candidate, cache_dir, force_download)


def _chosen(loader: Any, ontology: str, explicit_path: Any, cache_dir: Any,
            force_download: bool) -> Any:
    """**The file a slot takes, chosen and identified, or None when it is to be fetched**
    (``--force-download``, or no candidate under the roots: `_loaded` fetches it). Nothing is
    fetched or loaded here, so a build chooses both slots before either is (`_build_into`; K01
    part 2, fix round 5, the fifth probe's F3, BACKLOG 123, 2026-12-21: MONDO was downloaded and
    published into the cache before HPO's named file was checked)."""
    from src.ontology.resolver import NoOntologyCandidateError, select_ontology_file

    if explicit_path is not None:
        return select_ontology_file(ontology, explicit_path=explicit_path)
    if force_download:
        return None
    roots = _roots(loader, cache_dir)
    try:
        return select_ontology_file(ontology, roots=roots)
    except NoOntologyCandidateError:
        logger.info(
            "no %s file under %s; falling back to the configured sources",
            ontology, ", ".join(str(root) for root in roots) or "(no roots)",
        )
        return None


def _loaded(loader: Any, ontology: str, candidate: Any, cache_dir: Any,
            force_download: bool) -> Any:
    """The slot's ontology: `candidate` loaded (`_read_input`), or, with none, fetched into the
    cache (`OntologyLoader.fetch_ontology`, the download's own checks and writes)."""
    if candidate is not None:
        return _read_input(ontology, candidate.path,
                           lambda: loader.load(candidate.path, expect=ontology))
    roots = _roots(loader, cache_dir)
    if force_download:
        logger.info("--force-download: fetching %s rather than using what is present", ontology)
    return loader.fetch_ontology(ontology, force_download=force_download, roots=roots)


def _roots(loader: Any, cache_dir: Any) -> list[Path]:
    """The folders a slot with no file named is chosen from: the configured roots, then the
    cache."""
    roots = list(loader.settings.roots)
    # **The cache is a root whether it was named or defaulted**, and the first
    # version of this only added it when `--ontology-cache-dir` was passed.
    # That silently dropped `~/.shepherd/ontologies` — the default, and where
    # every existing install's files already are — so a build that used to open
    # them would have found no candidate and re-downloaded. `loader.cache_dir`
    # is the resolved one either way.
    #
    # **Last, and not special beyond that.** Its position is not precedence:
    # two candidates still refuse, wherever they are.
    cache_root = Path(cache_dir) if cache_dir is not None else getattr(loader, "cache_dir", None)
    if cache_root is not None:
        roots.append(Path(cache_root))
    return roots


def _selected[S](ontology: str, step: Callable[[], S]) -> S:
    """**The build's one boundary for an ontology's selection, load and download** (`step`),
    where **a check, read or listing the resolver typed as refused by the system**
    (`resolver.OntologyReadRefusedError`) is said as the build's refusal by its class
    (`_read_refused`, exit 1): the file named, chosen or found for the slot by its role, a file
    beside it by its name, a folder searched as one (`OntologyReadRefusedError.where`), as the
    loader's read is (K01 part 2, fix round 3, the third probe's A; BACKLOG 123, 2026-12-21).
    Until then the scan's refusal stopped the build as "Ontology selection stopped the build:"
    with the file's server path (exit 2), and the role's words came only when the refusal began
    after the scan. *Fix round 4 (the fourth probe's E, F, G and H, 2026-12-21): it held
    `select_ontology_file` alone; it holds the whole step now (`select_and_load`), so the
    named file's check, the loader's, and the download's check of its cache are inside it.*
    The resolver logged the exception where it caught it."""
    from src.ontology.resolver import OntologyReadRefusedError

    try:
        return step()
    except OntologyReadRefusedError as exc:
        raise _read_refused(ontology, exc.path, exc.error, verb=exc.verb, logged=True,
                            where=exc.where) from None


# ---------------------------------------------------------------------------
# The check of a graph export
# ---------------------------------------------------------------------------
def verify_graph_only(directory: Path, written: WorkspaceWrite) -> None:
    """The check of a graph export (a build without samples, the CLI only),
    which has no manifest to verify against: `kg.json` and the three graph
    tensors are read once each through the workspace readers, and each read's
    digest must be the one the writer returned as it wrote that file
    (`WorkspaceWrite.graph_digests`).

    Raises:
        ValueError: naming the file that is not what was written.
    """
    from src.kg.artifacts import GRAPH_ARTIFACTS
    from src.kg.graph import KnowledgeGraph
    from src.kg.storage.file_storage import read_graph_artifacts

    directory = Path(directory)
    _, graph = KnowledgeGraph.read_json(directory / GRAPH_ARTIFACTS["kg"])
    reads = dict(read_graph_artifacts(directory, map_location="cpu").reads)
    reads["kg"] = graph
    for role in GRAPH_ARTIFACTS:
        identity = reads.get(role)
        expected = written.graph_digests.get(role)
        if identity is None or identity.sha256 != expected:
            raise ValueError(
                f"{directory / GRAPH_ARTIFACTS[role]} is not the {role} this build wrote "
                f"({getattr(identity, 'sha256', None)!s:.12} read, {expected!s:.12} written)")


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------
def _stage(progress: Optional["JobProgress"], name: str, *, role: Optional[str] = None) -> None:
    if progress is not None:
        progress.stage(name, role=role)


def _check_digest(role: str, path: Any, digest: Optional[str],
                  given: Optional[SourceInput]) -> None:
    if not digest:
        # **Refused, not recorded as missing** (contract M3b). Every role is an
        # input this build requires, so a `files` record without one says a
        # required input went unidentified, and training, serving and
        # measurement refuse it. Since the Datasets round there is no fallback
        # hash of the path: the loader takes the digest of what it parsed.
        raise BuildRefused(
            f"The {role} ontology this build parsed cannot be identified: the loader "
            "recorded no digest of its bytes. Its workspace would be refused by training, "
            "serving and measurement (contract M3b). Load it from a file. Nothing was "
            "written.", reason="unidentified_source")
    if given is None or given.expect_sha256 is None or digest == given.expect_sha256:
        return
    if given.path is None:
        # The file the build chose itself (an ontology role with no path, the
        # CLI's selection), checked against the digest its caller expects.
        raise BuildRefused(
            f"The {_ROLE_WORDS[role]} this build took, {path}, is not the one expected: its "
            f"bytes have the SHA-256 {digest[:12]}…, and {given.expect_sha256[:12]}… was "
            "expected. Name the expected file, or expect this one. Nothing was written.",
            reason="digest_mismatch")
    raise BuildRefused(
        f"The {_ROLE_WORDS[role]} {path} is not the file chosen: its bytes have the "
        f"SHA-256 {digest[:12]}…, and {given.expect_sha256[:12]}… was chosen, so it "
        "changed after it was chosen. Choose the file again. Nothing was written.",
        reason="digest_mismatch")


def _refused_said(role: str, path: Any, exc: OSError, *, verb: str = "read",
                  logged: bool = False, where: str = "named") -> tuple[str, str]:
    """`_read_refused`'s words without "Nothing was written.", and the class (`system_refusals`):
    for a caller that says them among others (`check_request`)."""
    from src.config import system_refusals
    from src.ontology.resolver import BESIDE, FOLDER, STAGES
    from src.utils.logger import SAID

    refused = system_refusals.cause_class(exc)
    said = system_refusals.words(refused, verb)
    stage = STAGES[verb]
    name = Path(path).name if path else ""
    if where == FOLDER:
        what = f"folder {name}, searched for the {_ROLE_WORDS[role]},"
    elif where == BESIDE:
        what = f"file {name}, in a folder searched for the {_ROLE_WORDS[role]},"
    else:
        what = _ROLE_WORDS[role] + (f" ({name})" if role in ONTOLOGY_ROLES and path else "")
    if not logged:
        logger.warning("The %s %s (%s): %s", what, stage, said, path, exc_info=exc,
                       extra={SAID: True})
    return f"The {what} {stage} ({said}). {system_refusals.next_step(refused)}", refused


def _read_refused(role: str, path: Any, exc: OSError, *, verb: str = "read",
                  logged: bool = False, where: str = "named") -> BuildRefused:
    """**A read of `role`'s input file the system refused, said by its class**: "The HPO
    ontology (hp.obo) cannot be read (permission to read it is denied). Ask the administrator
    to check the file's permissions, then try again. Nothing was written.", the file named by
    its role (`_ROLE_WORDS`, an ontology's file by its name), never by its path, which the
    workspaces list and a page need not show; N3's class words and next step
    (`system_refusals`), never the system's text; the reason the read's class
    (`source_store.READ_REFUSED`). The exception goes to the log here, once, marked as said
    (`logger.SAID`), so a job's tail does not call it "An unexpected error". Nothing was
    published: the staging is removed (`write_and_publish`). *K01 part 2, fix round 3 (A):*
    `verb` the system refused (`system_refusals.READ`, or `CHECK` for an identity scan's
    check: "cannot be checked"); `logged` for an exception its catcher logged already (the
    identity scan's, `resolver._system_refused`), so it is logged once. *Fix round 4
    (2026-12-21):* `LIST` too ("cannot be listed"), and `where` (`resolver.NAMED`, `BESIDE`,
    `FOLDER`): a file beside the slot's under a folder searched is named by its file name, "The
    file hp_2026-09-01.obo, in a folder searched for the HPO ontology, cannot be read (…)", a
    folder so: "The folder cache, searched for the HPO ontology, cannot be listed (…)"."""
    words, refused = _refused_said(role, path, exc, verb=verb, logged=logged, where=where)
    return BuildRefused(f"{words} Nothing was written.", reason=READ_REFUSED[refused])


def _read_input[R](role: str, path: Any, read: Callable[[], R]) -> R:
    """**The build's one read of an input file** (K01 part 2, fix round 2, P1-1 and XL-4;
    BACKLOG 123, 2026-12-21): `read` (an ontology's load, `select_and_load`; an annotation
    file's parse, `_parse_annotations`) of `role`'s file at `path`, whose `OSError` from the
    system (one with an errno: an open, a descriptor's duplicate, a read) is the build's
    refusal by its class (`_read_refused`). Until then it left the build as the system's
    error: a ``--source``, path-flag or service build ended with Python's traceback carrying
    the system's text and the stored file's path, its job "An unexpected error … Ref:
    PermissionError". The scan that identifies an ontology first is said the same way
    (`_selected`; fix round 3, A), and every other check on the way (fix round 4)."""
    try:
        return read()
    except OSError as exc:
        if exc.errno is None:
            raise
        raise _read_refused(role, path, exc) from None


def _openable(path: Path) -> None:
    """`path` opened for reading once, without blocking, and closed: before a fetch, the read the
    build makes of an annotation file later is one the system lets it make (`_build_into`; K01
    part 2, fix round 5, the fifth probe's F3). An `OSError` is the caller's (`_read_input`)."""
    os.close(os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
                     | getattr(os, "O_BINARY", 0)))


def _parse_annotations(parser: HPOAnnotationParser, role: str, path: Path,
                       given: SourceInput, parse: Callable[[Path], T]) -> T:
    """Parse one annotation file through the same-read parser, then check
    the digest of the bytes it read (`last_reads`) against the one chosen.

    **The digest is checked first when the parse refuses those bytes too**
    (it refuses a file with no annotation row, markup, or the other role's
    header): a file changed after it was chosen is said as that
    (``digest_mismatch``), not as an unusable file, which the file chosen
    was not. A read the system refuses is said by its class (`_read_input`)."""
    try:
        parsed = _read_input(role, path, lambda: parse(path))
    except AnnotationFormatError as exc:
        read = parser.last_reads.get(role)
        if read is not None:
            _check_digest(role, path, read.sha256, given)
        raise BuildRefused(f"{_sentence(exc)} Nothing was written.",
                           reason="unusable_source") from exc
    _check_digest(role, path, parser.last_reads[role].sha256, given)
    return parsed


def hold_cancel(progress: Optional["JobProgress"]) -> Optional[Callable[[], None]]:
    """Hold SIGINT from the last check before a CLI build's publish on, and
    return what lets it go again if the publish does not happen; None where
    nothing is held (no progress: a build called as a function, by the probe
    or a test; a thread other than the main one). *Since the package round
    (2026-12-01)* the package jobs hold their own commits with it too
    (`src.evaluation.package_transfer`: an export's rename, an import's
    publishes into a workspace it reuses), so one rule holds every data job's
    commit point; it is public for them (it was ``_hold_cancel``).

    **Publishing is the commit point** (INTERFACE_SPEC §2.7) for every CLI
    build, by hand as for a job's child (`scripts/build_knowledge_graph.py`
    always gives a progress): a SIGINT that lands from the last parent check
    on is noted, not raised, so the publish and the stage `PUBLISHED` are
    never cut apart. If the publish does not happen, the returned release
    puts the handler back and raises a held SIGINT again: a cancel. After a
    publish the SIGINT stays held until the process ends, so the build ends
    as published (exit 0, read as completed, its summary printed), never as
    cancelled.

    **Held in Python, not by a signal mask** (as `src.utils.interrupts`
    holds a cancel): a mask set in the main thread alone does not hold a
    SIGINT the kernel gives another thread (the build has torch's at its
    publish), whose handler then raises in the main thread all the same.
    *Review of wt/build (BUILD-R5, 2026-11-29): the hold was such a mask,
    and only for a job's child; a Ctrl-C after a build by hand had published
    said "Cancelled: nothing was published".*"""
    if progress is None or threading.current_thread() is not threading.main_thread():
        return None
    held: List[int] = []

    def note(signum: int, frame: Any) -> None:
        held.append(signum)

    previous = signal.signal(signal.SIGINT, note)

    def release() -> None:
        signal.signal(signal.SIGINT, previous if previous is not None else signal.SIG_DFL)
        if held:
            signal.raise_signal(signal.SIGINT)

    return release


def _no_space(exc: OSError, where: Path) -> BuildRefused:
    return BuildRefused(
        f"The disk holding {where} filled while the build wrote its files ({exc.strerror}). "
        "Nothing was published, and this build's files were removed. Free some space and "
        "build again.", reason="no_space")


def _kept_apart(target: Path) -> None:
    """`write_and_publish`'s write rule: `target`, a new workspace, refused with
    ``kept_apart`` when it overlaps a folder the workspaces folder is kept apart
    from (`job_progress.job_write_apart`); nothing was written."""
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT
    from src.config.server_settings import DirectoryRefused
    from src.utils.job_progress import job_write_apart

    try:
        job_write_apart(KEY_WORKSPACES_ROOT, target, what="The workspace")
    except DirectoryRefused as exc:
        raise BuildRefused(f"{exc} Nothing was written.", reason="kept_apart",
                           problems={"name": str(exc)}) from None


def build_workspace(request: WorkspaceBuildRequest, *, verify: Callable[[Path], Any],
                    progress: Optional["JobProgress"] = None) -> WorkspaceBuildResult:
    """**Build one workspace and publish it whole** (the module docstring's
    order).

    Args:
        request: what to build, resolved once by the caller.
        verify: the whole check of a sampled workspace, run on the staging
            directory before the publish: the CLI and `setup_demo.py` pass
            `src.evaluation.workspace_check.verify_workspace`, which this layer
            cannot import. A graph export is checked by `verify_graph_only`.
        progress: the job's progress (`src.utils.job_progress.JobProgress`);
            None reports nothing. With one, each stage is reported and the
            parent is checked at each, and once more just before the publish.

    Returns:
        What was published.

    Raises:
        BuildRefused: a phase-one problem, a source that is not the one chosen
            or not usable, a budget too small for the allocation, a name taken
            at the publish, or a disk without room. Nothing was published.
        OntologyResolutionError, OntologyRoleError, OntologyImportError,
        OntologyFetchError, OntologySettingsError: the ontology selection's
            own refusals, as before.
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`), after the staging is removed.
    """
    started = time.monotonic()
    target = Path(request.target)
    _stage(progress, "checking")
    problems = check_request(request)
    if problems:
        raise _phase_one_refusal(problems, request)
    # **Both slots checked before either is fetched.** Checking inside each
    # slot meant `--hpo-path` with `--force-download` was refused only after
    # MONDO had already been downloaded and the cached `mondo.obo` replaced.
    named = [role for role in ONTOLOGY_ROLES
             if getattr(request.sources.get(role), "path", None) is not None]
    if request.force_download and named:
        from src.ontology.resolver import OntologyResolutionError

        flags = ", ".join(f"--{role}-path" for role in named)
        raise OntologyResolutionError(
            f"{flags} names a file and --force-download asks for a fresh copy; "
            "those are two different instructions and this build will not guess "
            "which one you meant. Nothing has been fetched. Drop one of them."
        )
    result = write_and_publish(
        target,
        lambda staging: _build_into(request, staging, verify=verify, progress=progress,
                                    started=started),
        staging_name=request.staging_name, progress=progress)
    return result._replace(target=target, seconds=round(time.monotonic() - started, 1))


def write_and_publish(target: Path, write: Callable[[Path], T], *,
                      staging_name: Optional[str] = None,
                      progress: Optional["JobProgress"] = None,
                      need_bytes: int = 0) -> T:
    """**Write a workspace into a staging directory beside `target`, then
    publish it whole** (steps 2 and 8-9 of `build_workspace`): the one staged
    publish every producer of a workspace goes through, `build_workspace` and
    the demo (`scripts/setup_demo.py`) alike.

    `target` must not exist; the free space is checked (`need_bytes`, what
    `write` will put there, and `MIN_FREE_BYTES` beyond them: a build knows no
    size and passes 0, a package import its files' bytes); the staging directory
    (`staging_name`, else ``.build-<pid>-<8 hex>``) is made beside it with
    ``mkdir(exist_ok=False)`` and handed to `write`, which writes and checks
    the workspace there and returns what it wrote. Then, for a CLI build (one
    given a progress), SIGINT is held from here on (`hold_cancel`) and the
    parent checked once more, and `publish_directory` renames the staging to
    `target` without replacing anything; the stage `PUBLISHED` follows. Any
    exception before the publish, a cancel or an orphaned job's among them,
    removes the staging, and a SIGINT held by then is raised again.

    **The write rule first** (2026-12-16; `server_settings.write_apart`, through
    `job_progress.job_write_apart`): before anything else, a new workspace is
    allowed only where Settings would allow the workspaces folder, so a build
    by name or by path, the demo, a service build and a package import judge
    one real place alike. A data job the runner started had its folders kept
    apart when it was started, and is not checked again.

    Returns:
        What `write` returned.

    Raises:
        BuildRefused: `target` overlaps a folder the workspaces folder is kept
            apart from (``kept_apart``), is taken (before the write, or by the
            time of the publish: nothing replaced), or the disk has no room.
        BaseException: whatever `write` raised, after the staging is removed.
    """
    target = Path(target)
    _kept_apart(target)
    if os.path.lexists(target):
        raise BuildRefused(
            f"{target} is already there, and a build never replaces anything: a workspace "
            "is published whole under a name nothing holds, or not at all. Choose another "
            "name, or move it away if it is not wanted. Nothing was written.",
            reason="name_taken", problems={"name": f"{target} is already there."})
    _require_free_space(target.parent, need_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / (staging_name
                               or f"{STAGING_PREFIX}{os.getpid()}-{secrets.token_hex(4)}")
    staging.mkdir(exist_ok=False)
    release = None
    try:
        value = write(staging)
        _stage(progress, "publishing")
        release = hold_cancel(progress)
        if progress is not None:
            progress.check_parent()
        try:
            publish_directory(staging, target)
        except FileExistsError:
            raise BuildRefused(
                f"{target} appeared while this workspace was built, and a build never "
                "replaces anything. It was left as it is, and this build's files were "
                "removed. Nothing was published; build again under another name.",
                reason="name_taken") from None
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if release is not None:
            # Not published: a SIGINT held since the last check is a cancel.
            release()
        raise
    if progress is not None:
        from src.utils.job_progress import PUBLISHED

        # Published already: the workspace is whole and stays, whatever
        # happened to the service in the moment since, and the stage says so
        # without a parent check (`JobProgress.stage`).
        progress.stage(PUBLISHED)
    logger.info("Workspace published: %s", target)
    return value


def _build_into(request: WorkspaceBuildRequest, staging: Path, *,
                verify: Callable[[Path], Any], progress: Optional["JobProgress"],
                started: float) -> WorkspaceBuildResult:
    """Steps 3 to 7 of `build_workspace`, into `staging`."""
    from src.kg.provenance import source_entry

    # --- Load ontologies ---
    # **Selection, not convention** (`PLAN_ONTOLOGY_PHASE2.md` §3.1). The build
    # used to open `<cache_dir>/<name>.obo` by name, so Phase 1's provenance
    # recorded what was used for an input nobody chose. Now a path names the
    # file, the configured roots are searched when none is given, and more than
    # one candidate refuses rather than picking.
    logger.info("Loading ontologies...")
    loader = OntologyLoader(cache_dir=request.ontology_cache_dir)
    paths = {role: Path(request.sources[role].path) for role in ANNOTATION_ROLES}
    # **Both slots chosen, and every file named checked, before anything is fetched** (K01 part
    # 2, fix round 5, the fifth probe's F3; BACKLOG 123, 2026-12-21). A slot chosen is identified
    # (`_chosen`: a named file's check and read, a folder's listing); a slot to be fetched is
    # fetched only after the other slot's file and each annotation file passed, the annotation
    # files opened once (`_openable`), so a refusal of the system on any of them is said before
    # a download. MONDO had been downloaded and published into the cache before HPO's named file
    # was checked, and both before an annotation file was read: "Nothing was fetched" was false.
    chosen: dict[str, Any] = {}
    for role in ONTOLOGY_ROLES:
        _stage(progress, "loading", role=role)
        given = request.sources.get(role)
        chosen[role] = _selected(role, partial(
            _chosen, loader, role, given.path if given is not None else None,
            request.ontology_cache_dir, request.force_download))
    if any(candidate is None for candidate in chosen.values()):
        for role in ANNOTATION_ROLES:
            _stage(progress, "parsing", role=role)
            _read_input(role, paths[role], partial(_openable, paths[role]))
    ontologies: Dict[str, Any] = {}
    for role in ONTOLOGY_ROLES:
        _stage(progress, "loading", role=role)
        given = request.sources.get(role)
        ontology = _selected(role, partial(_loaded, loader, role, chosen[role],
                                           request.ontology_cache_dir, request.force_download))
        # **The digest of what was parsed**, taken by the loader from the
        # handle it parsed: hashing the path after both slots had loaded
        # recorded whatever the path named by then.
        _check_digest(role, getattr(ontology, "source_path", None),
                      getattr(ontology, "source_digest", None), given)
        ontologies[role] = ontology
    mondo, hpo = ontologies["mondo"], ontologies["hpo"]

    # --- Parse annotation files: one read each, then the parse of those bytes ---
    parser = HPOAnnotationParser(mondo_ontology=mondo)
    _stage(progress, "parsing", role="phenotype_hpoa")
    logger.info("Parsing phenotype-disease annotations...")
    pheno_disease = _parse_annotations(parser, "phenotype_hpoa", paths["phenotype_hpoa"],
                                       request.sources["phenotype_hpoa"],
                                       parser.parse_phenotype_hpoa)
    _stage(progress, "parsing", role="genes_to_phenotype")
    logger.info("Parsing gene associations...")
    gene_pheno, gene_disease = _parse_annotations(
        parser, "genes_to_phenotype", paths["genes_to_phenotype"],
        request.sources["genes_to_phenotype"], parser.parse_genes_to_phenotype)

    # --- Build the KG, in the order it always had ---
    _stage(progress, "building")
    builder = KnowledgeGraphBuilder(config=KGBuilderConfig(
        include_ontology_hierarchy=True,
        include_orthologs=False,
        include_literature=False,
    ))
    # Step 1: MONDO disease nodes (first, so disease nodes exist for edges)
    logger.info("Adding MONDO disease nodes...")
    n_diseases = builder.add_ontology(mondo, NodeType.DISEASE)
    logger.info(f"  -> {n_diseases} disease nodes")
    # Step 2: HPO phenotype nodes
    logger.info("Adding HPO phenotype nodes...")
    n_phenos = builder.add_ontology(hpo, NodeType.PHENOTYPE)
    logger.info(f"  -> {n_phenos} phenotype nodes")
    # Step 3: phenotype-disease annotations
    logger.info("Adding phenotype-disease annotations...")
    n_pd_edges = builder.add_phenotype_disease_annotations(pheno_disease)
    logger.info(f"  -> {n_pd_edges} phenotype-disease edges")
    # Step 4: gene-disease and gene-phenotype associations
    logger.info("Adding gene associations...")
    n_genes, n_gd_edges = builder.add_gene_disease_associations(
        gene_disease, source=DataSource.HPO
    )
    logger.info(f"  -> {n_genes} gene nodes, {n_gd_edges} gene-disease edges")
    n_gp_edges = builder.add_gene_phenotype_associations(gene_pheno, source=DataSource.HPO)
    logger.info(f"  -> {n_gp_edges} gene-phenotype edges")

    # --- What this build consumed, collected from what it actually opened ---
    #
    # **Collected here, not discovered later.** This function is the only place
    # that holds all four handles at once; a scan of the ontology cache after
    # the fact would record whatever sits there now, which is a fact about the
    # machine and not about this build.
    sources: List[Dict[str, Any]] = []
    for role in ONTOLOGY_ROLES:
        ontology = ontologies[role]
        sources.append(source_entry(
            role=role, path=ontology.source_path, digest=ontology.source_digest,
            # The raw `data-version`, never `version` — that property falls back
            # to the OBO format version, which would record a file format as
            # though it were a release.
            declared_version=ontology.declared_version,
        ))
    for role in ANNOTATION_ROLES:
        # **The digest of the bytes the parser parsed** (BACKLOG 19.13): one
        # read, hashed and parsed; a file replaced after it is not recorded.
        sources.append(source_entry(role=role, path=paths[role],
                                    digest=parser.last_reads[role].sha256))
    # Named by the file and the stage they were counted at, because
    # `rows_skipped_unresolved_disease_id` is rows of one file at one parse and
    # not a total of everything a build discarded.
    source_counters = dict(getattr(parser, "last_hpoa_counts", {}) or {})
    # **How each file was named, and its receipts' facts** (K01, 2026-12-20): the
    # build record's section, beside the four fields; never provenance, so the
    # bound files and the fingerprint stay those of the same files built before.
    build_sources = sources_section(request, {
        entry["role"]: (entry["digest"], Path(str(entry["filename"])).name) for entry in sources},
        trio=hpo_trio(ontologies["hpo"].declared_version, parser.last_reads.get("phenotype_hpoa"),
                      receipts={role: given.receipts for role, given in request.sources.items()
                                if given is not None and named_by(role, given) == "store"}))

    kg = builder.build()
    statistics = kg.get_statistics()

    # **One writer produces a workspace, and this is a call to it**, into the
    # staging directory: allocate, refuse, write, digest, generate.
    _stage(progress, "writing")
    try:
        written = write_workspace(
            kg, staging,
            feature_dim=request.feature_dim,
            sources=sources,
            source_counters=source_counters,
            build_sources=build_sources,
            samples=request.samples,
            train_label=request.names.get("num_train", "num_train"),
            val_label=request.names.get("num_val", "num_val"),
        )
    except WorkspaceRefusal as exc:
        # **Only this exception, and that is the point.** `WorkspaceRefusal` is
        # raised before the writer touches the directory, so "Nothing was
        # written" is true by construction. A budget too small for its
        # allocation says which it is (`fields`), for a page that names it.
        raise BuildRefused(f"{_sentence(exc)} Nothing was written.",
                           reason="invalid_input",
                           problems=field_words(exc.fields, request.names),
                           fields=exc.fields) from exc
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise _no_space(exc, staging.parent) from exc
        raise

    # **The whole check, before anything is published**: what its consumers
    # will check, on the very files that are about to be published.
    _stage(progress, "verifying")
    try:
        if request.samples is not None:
            verify(staging)
        else:
            verify_graph_only(staging, written)
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise _no_space(exc, staging.parent) from exc
        raise

    return WorkspaceBuildResult(
        target=Path(request.target), written=written, sources=tuple(sources),
        statistics=statistics,
        ontology_paths={role: getattr(ontologies[role], "source_path", None)
                        for role in ONTOLOGY_ROLES},
        seconds=round(time.monotonic() - started, 1),
        build_sources=build_sources,
    )


def named_by(role: str, given: SourceInput | None) -> str:
    """How `given` named `role`'s file (`artifacts.NAMED_BY`): its own `named_by`,
    else ``path`` for a file it names by path and ``found`` for an ontology the
    build chose itself (`select_and_load`)."""
    if given is not None and given.named_by is not None:
        return given.named_by
    return "path" if given is not None and given.path is not None else "found"


def hpo_trio(hpo_declared_version: str | None, hpoa_read: Any,
             receipts: Mapping[str, Sequence[Mapping[str, Any]]] | None = None) -> dict[str, Any]:
    """**The HPO trio as this build parsed it** (the build record's ``hpo_trio``; KG
    K01, BACKLOG 123, 2026-12-20; the K01-K03 design, D1.9): the release of the HPO
    ontology, of phenotype.hpoa (its ``#hpo-version:``) and of the gene file (it
    declares none), each with how it is known, by `kg_sources.RELEASE_RULE` on the
    bytes parsed (`hpo_declared_version`: the ontology's ``data-version``;
    `hpoa_read`: the parser's `AnnotationRead` of phenotype.hpoa, its ``#hpo-version:``
    and its ``#version:`` as written, as the acquisition's check reads them: K01 fix
    round 1, 2026-12-20), and the verdict:
    ``same`` (the ontology and phenotype.hpoa name one release, and the gene file none
    or the same), ``differs`` (two known releases disagree) or ``not_known`` (the
    ontology's or phenotype.hpoa's is not known). Recorded and said, never refused:
    a mixed trio stays buildable (D1.9).

    **A part whose bytes declare nothing** (the gene file always) is known by the release
    a release Get asked for (K01 part 2, fix round 1, PI-2; BACKLOG 123, 2026-12-21):
    where the receipts this build read for that file (`receipts`, by role: a file named by
    ``--source``) record one release with basis ``requested``, that release with that
    basis, as Sources, the build form's trio and the record's own receipts say it; two
    asked releases that differ, or none, leave it not known. At 50987eb9 the gene file read
    ``none`` here whatever its receipt said, so the record's verdict could be ``same`` where
    the form said the gene annotations were made with another release."""
    from src.config.kg_sources import RELEASE_RULE, release_of
    from src.kg.artifacts import hpo_trio_verdict

    def asked(role: str, known: tuple[str | None, str]) -> tuple[str | None, str]:
        if known[1] != "none":
            return known
        releases = {str(receipt.get("release")) for receipt in (receipts or {}).get(role) or ()
                    if isinstance(receipt, Mapping) and receipt.get("release_basis") == "requested"
                    and isinstance(receipt.get("release"), str) and receipt.get("release")}
        return (releases.pop(), "requested") if len(releases) == 1 else known

    parts = {
        "ontology": asked("hpo", release_of("hpo", hpo_declared_version)),
        "phenotype_hpoa": asked("phenotype_hpoa", release_of(
            "phenotype_hpoa", getattr(hpoa_read, "version_as_written", None),
            hpo_version=getattr(hpoa_read, "hpo_version", None))),
        "genes_to_phenotype": asked("genes_to_phenotype", release_of("genes_to_phenotype", None)),
    }
    return {"release_rule": RELEASE_RULE,
            **{part: {"release": release, "basis": basis} for part, (release, basis) in parts.items()},
            "verdict": hpo_trio_verdict(*(release for release, _ in parts.values()))}


def sources_section(request: WorkspaceBuildRequest,
                    parsed: Mapping[str, tuple[str, str]], *,
                    trio: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """**The build record's ``sources`` section** (`artifacts.BUILD_SOURCES_RULE`;
    KG K01, BACKLOG 123, 2026-12-20; the K01-K03 design, D1.3, D1.4, §3.3): for
    each role, the SHA-256 of the bytes this build parsed and the file's name
    (`parsed`: role -> (digest, name)), how it was named (`named_by`) and, for a
    stored file, its receipts' facts (`artifacts.BUILD_RECEIPT_FACTS`; null when
    no receipt was consulted, a file named by path). **No path, locator or job
    id**: the workspaces list answers anyone (routes/lists.py). `trio`, when
    given, is the HPO trio the build parsed (`hpo_trio`, K01 commit 3)."""
    from src.kg.artifacts import BUILD_RECEIPT_FACTS, BUILD_SOURCES_RULE

    roles: dict[str, Any] = {}
    for role in SOURCE_ROLES:
        if role not in parsed:
            continue
        given = request.sources.get(role)
        how = named_by(role, given)
        digest, filename = parsed[role]
        receipts = None
        if how == "store":
            receipts = [{key: receipt[key] for key in BUILD_RECEIPT_FACTS if key in receipt}
                        for receipt in (given.receipts if given is not None else ())]
        roles[role] = {"sha256": digest, "filename": filename, "named_by": how,
                       "receipts": receipts}
    section: dict[str, Any] = {"rule": BUILD_SOURCES_RULE, "roles": roles}
    if trio is not None:
        section["hpo_trio"] = dict(trio)
    return section
