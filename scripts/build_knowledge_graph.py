#!/usr/bin/env python3
"""
Build Knowledge Graph for SHEPHERD-Advanced
=============================================
Builds a workspace (the knowledge graph, its tensors and, with
``--generate-samples``, its bound cohorts) from the four source files: MONDO,
HPO, phenotype.hpoa and genes_to_phenotype.txt.

**A thin entry** (the Datasets round, 2026-11-29; INTERFACE_SPEC §2.8): the
build itself is `src.kg.workspace_build.build_workspace`, which writes the
workspace into a hidden staging directory beside the target, checks it whole
(`src.evaluation.workspace_check.verify_workspace`) and only then publishes it
under its name in one step that never replaces anything. Datasets ›
Workspaces runs this command as the job runner's ``build`` job, with every
file named by ``--sources-dir`` and ``--source`` (`workspace_builds.build_job_args`,
which the deployment probe runs too; KG K01, 2026-12-20: until then by path and
``--expect-sha256``).

**An existing --workspace is refused before anything is read** (a behaviour
change: rebuilding into a directory in place is gone). A workspace is
published whole under a name nothing holds, or not at all.

**--workspace NAME or PATH, one meaning with train_model.py** (DLU round 2,
2026-12-09): a bare name (no path separator, not absolute) is a new workspace
of that name in the workspaces folder in effect -- SHEPHERD_WORKSPACES_ROOT
set for this command, else the folder saved in Settings › Data locations --
where Datasets › Workspaces' Build workspace puts one, the name held to the
same rule (`workspace_builds.new_workspace_target`); with no workspaces folder
in effect it is refused, and no directory is assumed. A value with a path
separator, or an absolute one, is a path, taken as given as before (``./NAME``
builds under the current directory). *Until then a bare name was a path under
the current directory: run in the checkout, it published the workspace in the
checkout's root.*

Where the files come from: Datasets › Sources (or `scripts/acquire_sources.py`)
gets them into the source files folder, each kept by its role and SHA-256
with a receipt; the one list of sources is
`src.ontology.settings.DEFAULT_ONTOLOGY_SOURCES` (deployment guide §4.12, "One
set of data locations for every entry point").
**A file is named in one of three ways** (DLU, 2026-12-09): ``--source
ROLE=SHA256``, a stored file of the source files folder in effect
(SHEPHERD_SOURCES_DIR set for this command, else the folder saved in Settings
› Data locations), found and checked by the lookup the Datasets build uses
(`server_lists.resolve_source`) and read against that digest; the role's own
path flag (``--mondo-path`` ...); or, for the two annotation files only,
``--external-dir DIR`` holding them under their fixed names (the old flat
folder, named explicitly). Without any of them the ontologies are chosen
among the configured roots and the ontology cache, or downloaded into that
cache (the automation path; it writes no receipt), and an annotation file is
refused: no folder is assumed. *Until then ``--external-dir`` defaulted to the
repository's data/external/.* **``--sources-dir DIR``** (KG K01, 2026-12-20)
names the source files folder ``--source`` finds its files in, instead of the
one in effect, checked as `scripts/acquire_sources.py` checks its own; the
service's build job always gives it. **How each file was named is recorded** in
the build record's ``sources`` section (``store``, ``path``, ``external_dir`` or
``found``), and a build with a file not named by ``--source`` says so after its
summary; the other ways keep working.

Usage:
    # Build a workspace with training samples from four stored files, each by
    # its role and digest (as Datasets › Sources lists them)
    python scripts/build_knowledge_graph.py --workspace hpo_2026 \\
        --source mondo=<sha256> --source hpo=<sha256> \\
        --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> \\
        --generate-samples --num-train 100000 --num-val 15000

    # Build a graph export only (no training samples; not trainable), the
    # annotation files from a folder named explicitly
    python scripts/build_knowledge_graph.py \\
        --workspace ~/SHEPHERD-data/workspaces/hpo_2026_graph \\
        --external-dir /srv/shepherd/annotations

    # Every file named, each checked against the digest it was chosen by
    python scripts/build_knowledge_graph.py --workspace W --generate-samples \\
        --num-train N --num-val N --mondo-path M --hpo-path H \\
        --phenotype-hpoa-path P --genes-to-phenotype-path G \\
        --expect-sha256 mondo=<hex> --expect-sha256 hpo=<hex> ...

Exit status: 0 published; 1 refused or failed (nothing published); 2 an
ontology selection or settings refusal (nothing published); 130 cancelled
(SIGINT): nothing published, the staging removed. The publish is the commit
point: a SIGINT from the last check before it on is held, and the build ends
as published (0), its summary printed.

Output files:
    <workspace>/kg.json             - Knowledge graph (JSON)
    <workspace>/node_features.pt    - Node feature tensors
    <workspace>/edge_indices.pt     - Edge index tensors
    <workspace>/num_nodes.json      - Node counts per type
    <workspace>/kg.provenance.json  - The four source files, by digest
    <workspace>/train_samples.json  - Training samples (if --generate-samples)
    <workspace>/val_samples.json    - Validation samples (if --generate-samples)
    <workspace>/split_manifest.json - Binds them to one build (if --generate-samples)
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.config.kg_sources import SOURCE_ROLES  # noqa: E402 - after the path is set

logger = logging.getLogger(__name__)

#: The fixed names of the annotation files in ``--external-dir``.
ANNOTATION_NAMES = {"phenotype_hpoa": "phenotype.hpoa",
                    "genes_to_phenotype": "genes_to_phenotype.txt"}
#: Exit statuses (module docstring).
EXIT_PUBLISHED, EXIT_REFUSED, EXIT_SELECTION, EXIT_CANCELLED = 0, 1, 2, 130
#: **How a run by hand names each number in a refusal**: by its flag
#: (`src.kg.workspace_build.NUMBER_FIELDS`, `WorkspaceBuildRequest.names`).
FLAGS = {"num_train": "--num-train", "num_val": "--num-val",
         "val_disease_fraction": "--val-disease-fraction", "sample_seed": "--sample-seed",
         "feature_dim": "--feature-dim"}


def _annotation_path(explicit: Optional[Path], external_dir: Optional[Path],
                     role: str) -> Optional[Path]:
    """An annotation file's path: the flag naming it, else its fixed name in
    ``--external-dir`` when one is named, else None (none given: the build's
    own check refuses it; no folder is assumed)."""
    if explicit is not None:
        return Path(explicit)
    return Path(external_dir) / ANNOTATION_NAMES[role] if external_dir is not None else None


def build_knowledge_graph(
    external_dir: Optional[Path],
    workspace: Path,
    feature_dim: int = 128,
    generate_samples: bool = False,
    num_train: Optional[int] = None,
    num_val: Optional[int] = None,
    val_disease_fraction: float = 0.15,
    sample_seed: int = 42,
    ontology_cache_dir: Path | None = None,
    mondo_path: Path | None = None,
    hpo_path: Path | None = None,
    force_download: bool = False,
    *,
    phenotype_hpoa_path: Path | None = None,
    genes_to_phenotype_path: Path | None = None,
    expect_sha256: Optional[Mapping[str, str]] = None,
    staging_name: Optional[str] = None,
    progress: Any = None,
    named_by: Mapping[str, str] | None = None,
    receipts: Mapping[str, Any] | None = None,
    sources_dir: Path | None = None,
) -> None:
    """Build a workspace from its four source files and publish it at
    `workspace`, which must not exist (`src.kg.workspace_build`).

    **The thin entry**, with its signature kept: its `main`, the deployment
    probe's phase F and the tests call it. It turns its arguments into a
    `WorkspaceBuildRequest`, calls `build_workspace` with the whole workspace
    check (`src.evaluation.workspace_check.verify_workspace`), and prints
    what was built. A refusal is a `SystemExit` carrying `BuildRefused`'s
    words (its `__cause__`); an ontology selection's refusal keeps its own
    type, as before.

    **The phase-one checks are the build's own, whole** (`check_request`,
    before anything is read): a taken name, the feature width, both budgets,
    the fraction and the seed, every problem at once, in the words the
    Datasets form and the runner's start give. *Review of wt/build (BUILD-R4,
    2026-11-29): this entry checked its budgets on its own first
    (`require_usable_budgets`, retired), so a taken name and every other
    problem went unsaid behind the first bad budget, and its refusal carried
    no `BuildRefused`.* The budgets have no default: full coverage needs a
    sample per allocated disease, and the audited universe allocates 8,990
    training and 1,587 validation diseases at f = 0.15 (measured on the
    deployment machine: 10,577 eligible), so no fixed default would succeed.

    **Each number is named as the caller knows it** in every refusal of it
    (the phase-one checks, and a budget the allocation turns out larger than,
    `require_budget_coverage`): by its flag (``--num-train``, `FLAGS`) for a
    run by hand. A Datasets build's child names it by the request's field
    (``num_train``) and reports which fields its refusal is about in its
    progress (`JobProgress.refused`), so the page that started it names each
    by its own label ("Train samples"). *Review of wt/build (BUILD-R7,
    2026-11-29): a Datasets build was told about a ``--num-train`` the form
    does not have.* *T08 (2026-11-30, DS-9/D3): the page then said
    ``num_train`` instead, and every other number's words named the
    library's parameter (``val_fraction``, ``seed``) on every surface.*

    **An expected digest goes with its role** (``expect_sha256``), whether
    the file is named here or the build chooses it (an ontology without
    ``--mondo-path`` / ``--hpo-path``, from the roots, the cache or a
    download): a file whose bytes are another's is refused, and nothing is
    published. *Review of wt/build (BUILD-R1, 2026-11-29): an expectation for
    an ontology with no path was dropped.*

    **How each file was named is recorded** (KG K01, BACKLOG 123, 2026-12-20):
    `named_by` maps a role to ``store`` (``--source``) for a stored file, whose
    `receipts` (plain data, each with its file's ``name``) the build record's
    ``sources`` section keeps the facts of; a role it leaves out is ``path``
    when its file is named here, ``external_dir`` for an annotation file taken
    from `external_dir`, and ``found`` for an ontology the build chooses. After
    the summary, a build with any file not named by ``--source`` says so
    (`NAMED_BY_PATH`); the exit status is unchanged. A graph export's next step
    names each file as this build named it (`_print_summary`), a stored one with
    ``--sources-dir`` `sources_dir` when the build was given one.

    Order matters, and is the build's: MONDO (disease nodes), HPO (phenotype
    nodes), phenotype.hpoa (phenotype-disease edges), genes_to_phenotype.txt
    (gene nodes, gene-phenotype and gene-disease edges).
    """
    from src.evaluation.workspace_check import verify_workspace
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import (
        BuildRefused,
        SourceInput,
        WorkspaceBuildRequest,
        build_workspace,
    )

    expected = dict(expect_sha256 or {})
    named = {"mondo": mondo_path, "hpo": hpo_path,
             "phenotype_hpoa": _annotation_path(phenotype_hpoa_path, external_dir,
                                                "phenotype_hpoa"),
             "genes_to_phenotype": _annotation_path(genes_to_phenotype_path, external_dir,
                                                    "genes_to_phenotype")}
    # By hand, the flags; a Datasets build's child, the request's own names.
    names = FLAGS if getattr(progress, "path", None) is None else {}
    annotations = {role: named[role] for role in ANNOTATION_NAMES}
    how = {role: "path" for role, path in (("mondo", mondo_path), ("hpo", hpo_path),
                                            ("phenotype_hpoa", phenotype_hpoa_path),
                                            ("genes_to_phenotype", genes_to_phenotype_path))
           if path is not None}
    how.update({role: "external_dir" for role in ANNOTATION_NAMES
                if role not in how and named[role] is not None})
    how.update(named_by or {})
    request = WorkspaceBuildRequest(
        target=Path(workspace),
        sources={role: SourceInput(Path(path) if path is not None else None,
                                   expected.get(role), named_by=how.get(role),
                                   receipts=tuple((receipts or {}).get(role) or ()))
                 for role, path in named.items()
                 if path is not None or expected.get(role) is not None},
        feature_dim=feature_dim,
        samples=(SampleBudget(num_train=num_train, num_val=num_val,
                              val_disease_fraction=val_disease_fraction, seed=sample_seed)
                 if generate_samples else None),
        ontology_cache_dir=ontology_cache_dir,
        force_download=force_download,
        staging_name=staging_name,
        names=names,
    )
    try:
        result = build_workspace(request, verify=verify_workspace, progress=progress)
    except BuildRefused as exc:
        if exc.fields and progress is not None:
            # Which numbers the refusal is about, for the page that started
            # this job to name by its labels (a run by hand writes nothing).
            progress.refused(exc.fields)
        raise SystemExit(str(exc)) from exc
    _print_summary(result, workspace=Path(workspace), annotations=annotations,
                   generate_samples=generate_samples, sources_dir=sources_dir)
    by_path = [role for role, entry in ((result.build_sources or {}).get("roles") or {}).items()
               if entry.get("named_by") != "store"]
    if by_path:
        print(NAMED_BY_PATH.format(roles=", ".join(by_path)))


#: **What a build says after its summary when a file was not named by ``--source``**
#: (KG K01, BACKLOG 123, 2026-12-20; the K01-K03 design, D1.3): the path flags,
#: ``--external-dir``, the roots, the cache and the loader's download keep working,
#: labelled here and in the build record (``named_by``); their retirement is K11's.
NAMED_BY_PATH = ("Built from files named by path ({roles}): no receipt says where they came "
                 "from. Name stored files with --source ROLE=SHA256.")


def _print_summary(result: Any, *, workspace: Path, annotations: Mapping[str, Path],
                   generate_samples: bool, sources_dir: Path | None = None) -> None:
    stats = result.statistics
    print("\n" + "=" * 60)
    print("Knowledge Graph Construction Complete")
    print("=" * 60)
    print(f"  Time: {result.seconds:.1f}s")
    print(f"  Total nodes: {stats['total_nodes']:,}")
    print(f"  Total edges: {stats['total_edges']:,}")
    print("  Nodes by type:")
    for nt, count in sorted(stats["nodes_by_type"].items()):
        print(f"    {nt}: {count:,}")
    print("  Edges by type:")
    for et, count in sorted(stats["edges_by_type"].items()):
        print(f"    {et}: {count:,}")
    print(f"  Workspace: {workspace}")

    # **Name what was produced, and print only the steps that work on it.**
    # Without cohorts this is a graph export, not a trainable workspace: nothing
    # records which export the tensors are, so `train_model.py` and serving
    # both refuse it. Printing the training command anyway is how an operator
    # learns that at the end of a 30-minute build instead of at the start.
    if generate_samples:
        print(f"\n  Training samples: {len(result.written.train_samples)}")
        print(f"  Validation samples: {len(result.written.val_samples)}")
    else:
        print("\n  Cohorts: none (graph export only, --generate-samples not given)")
        print("  This workspace CANNOT be trained on or served:")
        print("  no split manifest binds these tensors to this export.")

    # **Two training stages, and no shortest-path step** (K7, D8): a task
    # model is a base trained on this workspace, then its task models
    # fine-tuned from it; nothing it trains or serves reads a shortest-path
    # table, so precomputing one is not a step of building a model.
    # **Each path one argument when pasted** (B5, 2026-12-15): quoted for this
    # platform's shell (`command_text.shell_word`); a path with a space split
    # into two until then.
    from src.utils.command_text import shell_word

    print("\nNext steps:")
    if generate_samples:
        print("  # Train a base (KG link prediction), then fine-tune its task models")
        from src.utils.gpu_lock import training_step_lines

        for line in training_step_lines(workspace):
            print(line)
        print(f"  python scripts/train_model.py --data-dir {shell_word(workspace)} --stage base")
        print("  # then, from the base run's checkpoint, on the dashboard's Research >")
        print("  # Prepare > Fine-tune, or one task here (disease, gene or patients_like_me):")
        print(f"  python scripts/train_model.py --data-dir {shell_word(workspace)} "
              "--stage finetune \\")
        print("      --task disease --finetune-from <base run>/checkpoints/last.pt")
    else:
        print("  # Complete the workspace before training. Cohorts cannot be")
        print("  # added to an export afterwards -- only the writer that exported")
        print("  # the tensors can vouch for their digests -- so this builds another")
        print("  # workspace (a build never replaces one):")
        print("  python scripts/build_knowledge_graph.py --workspace <new workspace> \\")
        # **Each file named as this build named it** (2026-12-21, after the N3 merge;
        # the K01 probe's observation): a stored file by --source ROLE=SHA256, with
        # the --sources-dir this build was given, never by its path in the store, which
        # names it by path (`NAMED_BY_PATH`); any other by its path flag, as before.
        roles = (getattr(result, "build_sources", None) or {}).get("roles") or {}
        stored = {role: entry.get("sha256") for role, entry in roles.items()
                  if entry.get("named_by") == "store"}
        if stored and sources_dir is not None:
            print(f"      --sources-dir {shell_word(sources_dir)} \\")
        for role, flag in (("phenotype_hpoa", "--phenotype-hpoa-path"),
                           ("genes_to_phenotype", "--genes-to-phenotype-path")):
            named = (f"--source {role}={stored[role]}" if role in stored
                     else f"{flag} {shell_word(annotations[role])}")
            print(f"      {named} \\")
        print("      --generate-samples \\")
        # **The files this build used, named.** Without them the printed
        # command rebuilt from whatever the roots held next time, which after a
        # new release lands is a different ontology under the same command.
        paths = result.ontology_paths
        ontologies = [f"--source {role}={stored[role]}" if role in stored
                      else f"--{role}-path {shell_word(paths[role])}" for role in ("mondo", "hpo")]
        print(f"      {' '.join(ontologies)} \\")
        print("      --num-train <n> --num-val <n>")
    print("=" * 60)


def _expected_digests(values: List[str], flag: str = "--expect-sha256") -> Dict[str, str]:
    """``ROLE=HEX`` pairs (``--expect-sha256``, ``--source``), by role."""
    out: Dict[str, str] = {}
    for value in values:
        role, sep, digest = value.partition("=")
        if not sep or role not in SOURCE_ROLES or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"{flag} {value[:80]!r} is not ROLE=HEX, a role "
                             f"({', '.join(SOURCE_ROLES)}) and a SHA-256 in lower-case hex. Nothing "
                             "was read or written.")
        if role in out:
            raise SystemExit(f"{flag} names {role} twice. Nothing was read or written.")
        out[role] = digest
    return out


#: Each role's own path flag, as `args` holds it.
PATH_ARGS = {"mondo": "mondo_path", "hpo": "hpo_path", "phenotype_hpoa": "phenotype_hpoa_path",
             "genes_to_phenotype": "genes_to_phenotype_path"}


def _named_files(args: argparse.Namespace, root: Path | None = None) -> tuple:
    """**Each role's file as this command names it**, the digests it must have,
    how each was named and a stored file's receipts (DLU, 2026-12-09; KG K01,
    2026-12-20): a role's path flag as given; ``--source ROLE=HEX`` found by the
    one resolution the Datasets build and the probe use
    (`server_lists.resolve_source_entry`: one kept file of that role and digest,
    with a receipt saying it was checked as buildable), in `root`
    (``--sources-dir``) when given, else in the source files folder in effect,
    its digest then expected, named ``store``, with its receipts (each with its
    file's ``name``); an annotation file neither names is taken from an
    explicit ``--external-dir`` or refused. Nothing is guessed: not a first,
    latest or default file, and no folder. Refusals are SystemExits, before
    anything is read or written."""
    expected = _expected_digests(args.expect_sha256)
    stored = _expected_digests(args.source, "--source")
    paths = {role: getattr(args, attr) for role, attr in PATH_ARGS.items()}
    for role, digest in stored.items():
        flag = "--" + PATH_ARGS[role].replace("_", "-")
        if paths[role]:
            raise SystemExit(f"--source {role} and {flag} name the {role} file twice; give "
                             "one. Nothing was read or written.")
        if expected.get(role, digest) != digest:
            raise SystemExit(f"--source {role} and --expect-sha256 {role} name two digests. "
                             "Nothing was read or written.")
    named_by: dict[str, str] = {}
    receipts: dict[str, tuple] = {}
    if stored:
        from src.api.services.server_lists import ServerListRefused, resolve_source_entry

        for role, digest in stored.items():
            try:
                entry = resolve_source_entry(role, digest, root=root)
            except ServerListRefused as exc:
                # The store's facts, then each of its steps once, each its own sentence
                # (`ServerListRefused.sentences`; P8-2, 2026-12-21: a full stop of this
                # reader's own after them said "…then try again.. Nothing was read or written.").
                raise SystemExit(f"--source {role}: {exc.sentences()} Nothing was read or "
                                 "written.") from None
            paths[role] = str(entry.path)
            expected[role] = digest
            named_by[role] = "store"
            # Each named by the file the store read it from (K01 fix round 3, K01-P2-2,
            # 2026-12-21): `file_name()` is the name a new receipt is given from its fields.
            receipts[role] = tuple({**receipt.as_json(), "name": receipt.name}
                                   for receipt in entry.receipts)
    if args.external_dir is None:
        missing = [role for role in ANNOTATION_NAMES if not paths[role]]
        if missing:
            raise SystemExit(
                f"No {' or '.join(ANNOTATION_NAMES[role] for role in missing)} is named, and no "
                "folder is assumed. Name each annotation file with --source ROLE=SHA256 (a file "
                "kept in the source files folder in effect: Settings › Data locations, or "
                "SHEPHERD_SOURCES_DIR set for this command), with its own path flag "
                "(--phenotype-hpoa-path, --genes-to-phenotype-path), or name the folder holding "
                "both with --external-dir. Nothing was read or written.")
    return paths, expected, named_by, receipts


def _sources_root(args: argparse.Namespace) -> Path | None:
    """**The source files folder ``--sources-dir`` names** (KG K01, BACKLOG 123,
    2026-12-20; the K01-K03 design, D1.2), resolved as `acquire_sources.py`
    resolves its own: checked by the folder's own rule
    (`server_settings.command_folder`) and kept apart from the folders in effect
    as Settings keeps it (`command_folders_apart`); a job the runner started
    compares only the folders it was given (`job_progress.started_by_runner`).
    None without the flag: ``--source`` then resolves in the folder in effect,
    as before. A refusal is said and the command exits 2 (a settings refusal),
    before anything is read or written."""
    if args.sources_dir is None:
        return None
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.config.server_settings import DirectoryRefused, command_folder, command_folders_apart
    from src.utils.job_progress import started_by_runner

    try:
        root = command_folder(KEY_SOURCES_DIR, Path(args.sources_dir), flag="--sources-dir")
        command_folders_apart(
            {KEY_SOURCES_DIR: root}, flags={KEY_SOURCES_DIR: "--sources-dir"},
            in_effect=not (args.progress_file is not None
                           and started_by_runner(Path(args.progress_file))))
    except DirectoryRefused as exc:
        said = str(exc).rstrip()
        print(f"--sources-dir {args.sources_dir}: {said}{'' if said.endswith('.') else '.'} "
              "Nothing was read or written.", file=sys.stderr, flush=True)
        sys.exit(EXIT_SELECTION)
    return root


def main():
    parser = argparse.ArgumentParser(
        description="Build a production knowledge graph for SHEPHERD-Advanced"
    )
    parser.add_argument(
        "--workspace",
        type=str,
        required=True,
        metavar="NAME|PATH",
        help="The workspace to build: a name (no path separator) is a new workspace in the "
             "workspaces folder in effect (Settings › Data locations, or "
             "SHEPHERD_WORKSPACES_ROOT set for this command), as train_model.py --workspace "
             "names one; a path (./NAME, or an absolute one) builds there. It must not "
             "exist: a build is published whole under a name nothing holds, and never "
             "replaces anything",
    )
    parser.add_argument(
        "--source", action="append", default=[], metavar="ROLE=SHA256",
        help="A source file kept in the source files folder in effect (Settings › Data "
             "locations, or SHEPHERD_SOURCES_DIR set for this command), by its role (mondo, "
             "hpo, phenotype_hpoa, genes_to_phenotype) and SHA-256, as Datasets › Sources "
             "lists it: found and checked as the Datasets build finds it, and read against "
             "that digest. Repeat per role",
    )
    parser.add_argument(
        "--sources-dir", type=str, default=None, metavar="DIR",
        help="The source files folder --source finds its files in (as Datasets › Sources "
             "keeps them, by role and digest), instead of the one in effect; checked and kept "
             "apart as acquire_sources.py --sources-dir is. Only with --source",
    )
    parser.add_argument(
        "--external-dir",
        type=str,
        default=None,
        help="A folder holding phenotype.hpoa and genes_to_phenotype.txt under those names, "
             "for an annotation file named neither by --source nor by its own flag. No "
             "folder is assumed: without it such a file is refused",
    )
    parser.add_argument(
        "--phenotype-hpoa-path", type=str, default=None,
        help="The disease annotation file (phenotype.hpoa) to build from, by its path",
    )
    parser.add_argument(
        "--genes-to-phenotype-path", type=str, default=None,
        help="The gene annotation file (genes_to_phenotype.txt) to build from, by its path",
    )
    parser.add_argument(
        "--expect-sha256", action="append", default=[], metavar="ROLE=HEX",
        help="The SHA-256 a source file must have (repeat per role: mondo, hpo, "
             "phenotype_hpoa, genes_to_phenotype), whether its flag names it or the "
             "build chooses it (an ontology from the roots, the cache or a download). "
             "A file whose bytes are another's is refused, and nothing is published",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=128,
        help="Dimensionality of node feature vectors (default: 128)",
    )
    parser.add_argument(
        "--ontology-cache-dir",
        type=str,
        default=None,
        help="Directory for cached ontology files (default: ~/.shepherd/ontologies/). "
             "Searched LAST, after the roots in configs/deployment.yaml. It no "
             "longer opens <name>.obo by convention: if it holds more than one "
             "candidate for an ontology — a .obo and a .owl, for instance — the "
             "build refuses and asks for --mondo-path / --hpo-path",
    )
    parser.add_argument(
        "--mondo-path",
        type=str,
        default=None,
        help="The MONDO ontology file to build from. Wins over every root and "
             "over the cache; a path that does not exist refuses rather than "
             "falling back",
    )
    parser.add_argument(
        "--hpo-path",
        type=str,
        default=None,
        help="The HPO ontology file to build from, with the same rule as "
             "--mondo-path",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Fetch the ontologies again rather than using what is present. "
             "Refused together with --mondo-path / --hpo-path: naming a file "
             "and demanding a fresh download are two different instructions",
    )
    parser.add_argument(
        "--generate-samples",
        action="store_true",
        help="Generate training/validation samples from the KG",
    )
    parser.add_argument(
        "--num-train", type=int, default=None,
        help="Training sample budget. Required with --generate-samples: it must "
             "be at least the number of diseases allocated to training, and that "
             "count depends on the workspace. There is no default, because any "
             "fixed one would fail on a real disease universe.",
    )
    parser.add_argument(
        "--val-disease-fraction",
        type=float, default=0.15,
        help="Fraction of eligible diseases withheld from training and used for "
             "validation. 0.15 is the upstream value (EVALUATION_COHORTS 1.6). "
             "The split is at the DISEASE level: a withheld disease keeps its "
             "knowledge-graph node and edges and loses only its labelled patient "
             "examples.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int, default=42,
        help="Root seed for allocation and generation. Allocation, training and "
             "validation draw from independent derived streams, so changing a "
             "sample budget cannot move the disease cut.",
    )
    parser.add_argument(
        "--num-val", type=int, default=None,
        help="Validation sample budget. Required with --generate-samples, and at "
             "least the number of diseases allocated to validation. No default, "
             "for the same reason as --num-train.",
    )
    parser.add_argument(
        "--job-id", default=None,
        help="The job this build is (the job runner gives it): its staging is "
             "<parent>/.build-<job id>",
    )
    parser.add_argument(
        "--progress-file", default=None,
        help="Where this build reports its progress (the job runner gives it)",
    )
    args = parser.parse_args()
    if args.sources_dir is not None and not args.source:
        parser.error("--sources-dir names the folder --source finds its files in; give "
                     "--source ROLE=SHA256 with it. Nothing was read or written.")

    from src.utils.job_progress import JobOrphaned, JobProgress

    try:
        # **The progress first, inside the cancel handler** (a data job's
        # child, `src.utils.job_progress`): it takes the cancel the runner held
        # while this process started, and from then on the parent is watched,
        # before any staging exists. A cancel that lands here, or while the
        # imports below run, ends the build as a cancel (exit 130, the words
        # below), never as a traceback. A run by hand has one too, with no
        # file (it writes nothing and watches no parent): the publish is this
        # process's commit point either way, so a SIGINT from the last check
        # before it on is held and the build ends as published, never called
        # cancelled (`workspace_build.hold_cancel`; review of wt/build,
        # BUILD-R5, 2026-11-29).
        args.progress = JobProgress(Path(args.progress_file) if args.progress_file else None)
        from src.utils.logger import job_logging

        job_logging("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

        from src.ontology.loader import OntologyFetchError, OntologyImportError
        from src.ontology.resolver import OntologyResolutionError
        from src.ontology.roles import OntologyRoleError
        from src.ontology.settings import OntologySettingsError

        try:
            _run_build(args)
        except (OntologyResolutionError, OntologyRoleError, OntologyImportError,
                OntologyFetchError, OntologySettingsError) as exc:
            # The refusals are written for an operator; a traceback would bury them.
            print(f"\nOntology selection stopped the build:\n{exc}", file=sys.stderr)
            sys.exit(EXIT_SELECTION)
    except KeyboardInterrupt:
        print("Cancelled: nothing was published, and this build's files were removed.",
              file=sys.stderr, flush=True)
        sys.exit(EXIT_CANCELLED)
    except JobOrphaned as exc:
        print(f"Stopped: {exc}. This build's files were removed.", file=sys.stderr,
              flush=True)
        sys.exit(EXIT_REFUSED)


def _is_bare_name(value: str) -> bool:
    """Whether ``--workspace`` gives a name, not a path: no path separator of
    this system and not absolute."""
    separators = [sep for sep in (os.sep, os.altsep) if sep]
    return not Path(value).is_absolute() and not any(sep in value for sep in separators)


def _target(value: str) -> Path:
    """**Where ``--workspace`` builds** (DLU round 2, 2026-12-09; one meaning
    with train_model.py's ``--workspace``): a bare name (`_is_bare_name`) is a
    new workspace of that name in the workspaces folder in effect, where
    Datasets › Workspaces' Build workspace puts one, the name held to its rule
    (`workspace_builds.new_workspace_target`); anything else is a path, taken
    as given, as before. Refusals are SystemExits, before anything is read or
    written: a bare name with no workspaces folder in effect, or that is not a
    workspace name. No directory is assumed.

    Where a workspace may be written is not decided here: the build's one
    publish keeps the write rule for a name and a path alike (2026-12-16;
    `workspace_build.write_and_publish`), so the two agree for one real place
    (until then only a bare name was kept apart here, and a path into the
    source files or transfer folder was built)."""
    if not _is_bare_name(value):
        return Path(value)
    from src.api.services.server_lists import ServerListRefused
    from src.api.services.workspace_builds import new_workspace_target

    try:
        return new_workspace_target(value)
    except ServerListRefused as exc:
        said = str(exc).rstrip()
        said = said[:1].upper() + said[1:]
        raise SystemExit(
            f"--workspace {value[:80]!r} is a name, so the workspace is built in the "
            f"workspaces folder in effect. {said}{'' if said.endswith('.') else '.'} A path "
            f"builds where it names instead (./{value[:80]}, or an absolute path). Nothing "
            "was read or written."
        ) from None


def _run_build(args):
    if args.job_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",
                                                    args.job_id):
        raise SystemExit(f"--job-id {args.job_id[:80]!r} is not a plain job id. Nothing was "
                         "read or written.")
    workspace = _target(args.workspace)
    sources_dir = _sources_root(args)
    paths, expected, named_by, receipts = _named_files(args, sources_dir)
    build_knowledge_graph(
        external_dir=Path(args.external_dir) if args.external_dir else None,
        workspace=workspace,
        feature_dim=args.feature_dim,
        generate_samples=args.generate_samples,
        num_train=args.num_train,
        num_val=args.num_val,
        val_disease_fraction=args.val_disease_fraction,
        sample_seed=args.sample_seed,
        ontology_cache_dir=Path(args.ontology_cache_dir) if args.ontology_cache_dir else None,
        mondo_path=Path(paths["mondo"]) if paths["mondo"] else None,
        hpo_path=Path(paths["hpo"]) if paths["hpo"] else None,
        force_download=args.force_download,
        phenotype_hpoa_path=(Path(paths["phenotype_hpoa"]) if paths["phenotype_hpoa"]
                             else None),
        genes_to_phenotype_path=(Path(paths["genes_to_phenotype"])
                                 if paths["genes_to_phenotype"] else None),
        expect_sha256=expected,
        staging_name=f".build-{args.job_id}" if args.job_id else None,
        progress=getattr(args, "progress", None),
        named_by=named_by,
        receipts=receipts,
        sources_dir=sources_dir,
    )


if __name__ == "__main__":
    main()
