#!/usr/bin/env python3
"""
Export a package: a workspace, or a model with its workspace, into the transfer folder
====================================================================================
`docs/working/packages/SPEC.md` §B (the package round, 2026-12-01). The one
export (`src.evaluation.package_transfer.export_package`) as a command: the job
runner starts it as the data job ``package_export`` (Datasets › Workspaces'
Export…, Models' Export with its workspace…), and an operator can run it by
hand. Run by the service it reads no settings: the service resolved every path
once and passes each::

    python scripts/export_package.py --transfer-dir /media/shepherd/STICK \\
        --device 2049 --name demo-disease-20261201 --contents model \\
        --workspace-dir /srv/shepherd/workspaces/demo --workspace-name demo \\
        --fingerprint <sha256 of split_manifest.json> \\
        --run gatv2/20261001-000000_base_aaaaaa --run gatv2/20261002-000000_disease_bbbbbb \\
        --model gatv2/20261002-000000_disease_bbbbbb/last.pt=<sha256> \\
        [--sources-dir /srv/shepherd/sources --source mondo=<sha256> ...] \\
        [--lineage '<JSON>'] [--results --registry /srv/shepherd/registry]

``--device`` is the transfer folder's device number (``os.stat(...).st_dev``)
as the service read it: a drive replaced or pulled since stops the export.

**Run by hand, a folder flag may be left out** (DLU round 2, 2026-12-09): the
folder is then the one in effect, read by the shared resolution
(`server_settings.command_folder`: its SHEPHERD_* variable set for this
command, else the folder saved in Settings › Data locations) --
``--transfer-dir``; ``--sources-dir`` with ``--source``; ``--registry`` with
``--results`` -- and ``--workspace-dir`` is the workspace the server lists as
``--workspace-name`` in the workspaces folder in effect
(`server_lists.resolve_workspace`). A folder named is checked by its own rule
(the transfer and source files folders outside the repository, as the
server's). Nothing set and nothing named: refused (exit 2), naming the setting
and the flag; no folder is assumed. Since 2026-12-15 (B3) the folders an
export uses, named or in effect, are kept apart as Settings keeps them
(`server_settings.command_folders_apart`; the transfer folder from the
workspaces folder in effect too, and since Codex's recheck of 116ce00c,
2026-12-15, from the workspace exported): an overlap is refused (exit 2)
before anything is written. A job the service started keeps the service's
check and reads no setting.

``--lineage`` (a model package, SPEC I.2.4) is the runs the model was trained
from that do not travel, base first, as compact JSON
(`package_format.encode_lineage`, the service's `lineage_argument`): read by
the record's own rules (`parse_lineage`), at most
`package_transfer.LINEAGE_ARGUMENT_MAX` bytes (a longer one is refused in
words: on the command line, every input of the job is in the one command the
runner logs), and its last generation must be the one the carried runs'
checkpoints name as their parent, by their bytes. ``--results --registry DIR``
(Models' "Include its test results and test data" ticked) carries the kept
test results of the carried checkpoints and the data versions they were
measured on, gathered by the registry's own readers with this workspace's
binding (`package_results.gather`); what stays is said.

**As a data job** (`TrainingManager.start_data_job`) the runner appends
``--job-id`` and ``--progress-file``. The command builds its `JobProgress`
before anything else (the runner starts it with SIGINT held, and a cancel
that came while it started is taken there). Its staging is
``<transfer>/.incoming/<job_id>``, removed on every way out but the publish;
the package appears under its name only whole, by one rename that replaces
nothing, after which SIGINT stays held, so a cancel that comes later changes
nothing. Run by hand, without ``--job-id``, it takes an id of the runner's own
form (`TrainingManager.new_job_id`).

**What it prints.** Published: one line naming the package and its size,
and with ``--results`` one line of the test results carried and of those that
stayed here, by cause. A refusal: its words on stderr after "Not exported: "
(§B.5), the last line, so a page that shows the job's last output shows them,
its reason also said in the job's progress (`package_transfer.record_refusal`,
so a page chooses the next step by it).

Exit status: 0 published; 1 refused or failed (nothing published); 2 an
argument this command cannot act on, nothing done; 130 cancelled (SIGINT) or
stopped because the service that started it is gone (`JobOrphaned`): nothing
published, the staging removed.

Module: scripts/export_package.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config.deployment_settings import (  # noqa: E402 - after the path is set
    KEY_REGISTRY,
    KEY_SOURCES_DIR,
    KEY_TRANSFER_DIR,
)

#: Exit statuses (module docstring).
EXIT_PUBLISHED, EXIT_REFUSED, EXIT_USAGE, EXIT_CANCELLED = 0, 1, 2, 130

#: A job id names a staging folder: one plain component.
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class UsageError(ValueError):
    """An argument this command cannot act on; nothing was done."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a workspace, or a model with its workspace, as a package into the "
                    "transfer folder.")
    parser.add_argument("--transfer-dir", default=None, type=Path,
                        help="the transfer folder (absolute; it must exist, outside the "
                             "repository). Omitted, the transfer folder in effect (Settings › "
                             "Data locations, or SHEPHERD_TRANSFER_DIR set for this command)")
    parser.add_argument("--device", required=True, type=int,
                        help="the transfer folder's device number as the service read it")
    parser.add_argument("--name", required=True, help="the package's folder name")
    parser.add_argument("--contents", required=True, choices=("workspace", "model"),
                        help="what the package holds")
    parser.add_argument("--workspace-dir", default=None, type=Path,
                        help="the workspace exported (absolute). Omitted, the workspace listed "
                             "as --workspace-name in the workspaces folder in effect")
    parser.add_argument("--workspace-name", required=True, help="the workspace's listed name")
    parser.add_argument("--fingerprint", required=True,
                        help="the SHA-256 of the workspace's split_manifest.json, as listed")
    parser.add_argument("--run", action="append", default=[], metavar="LAYOUT/RUN",
                        help="a run of a model package (the model's and its ancestors')")
    parser.add_argument("--model", default=None, metavar="LAYOUT/RUN/FILE=SHA256",
                        help="the checkpoint chosen, with its SHA-256 as listed")
    parser.add_argument("--sources-dir", default=None, type=Path,
                        help="the source files folder (absolute), with --source. Omitted, the "
                             "source files folder in effect")
    parser.add_argument("--source", action="append", default=[], metavar="ROLE=SHA256",
                        help="a source file carried, by its role and digest")
    parser.add_argument("--lineage", default=None, metavar="JSON",
                        help="the runs the model was trained from that do not travel, base "
                             "first (a model package)")
    parser.add_argument("--results", action="store_true",
                        help="carry the test results of the carried checkpoints (with "
                             "--registry)")
    parser.add_argument("--registry", default=None, type=Path,
                        help="the results registry (absolute), with --results. Omitted, the "
                             "results registry in effect")
    parser.add_argument("--job-id", default=None,
                        help="names this job's staging (the runner gives it)")
    parser.add_argument("--progress-file", default=None, type=Path,
                        help="where this job reports its progress (the runner gives it)")
    return parser


def _runs(values: Sequence[str]) -> Tuple[Tuple[str, str], ...]:
    out: List[Tuple[str, str]] = []
    for value in values:
        parts = value.split("/")
        if len(parts) != 2 or not all(parts):
            raise UsageError(f"--run {value[:80]!r} is not LAYOUT/RUN")
        out.append((parts[0], parts[1]))
    return tuple(out)


def _model(value: Optional[str]) -> Optional[Tuple[str, str, str, str]]:
    if value is None:
        return None
    where, sep, sha256 = value.rpartition("=")
    parts = where.split("/")
    if not sep or len(parts) != 3 or not all(parts) or not _DIGEST.fullmatch(sha256):
        raise UsageError(f"--model {value[:80]!r} is not LAYOUT/RUN/FILE=SHA256")
    return parts[0], parts[1], parts[2], sha256


def _sources(values: Sequence[str]) -> Dict[str, str]:
    from src.config.kg_sources import SOURCE_ROLES

    out: Dict[str, str] = {}
    for value in values:
        role, sep, sha256 = value.partition("=")
        if not sep or role not in SOURCE_ROLES or not _DIGEST.fullmatch(sha256):
            raise UsageError(f"--source {value[:80]!r} is not ROLE=SHA256 "
                             f"(ROLE one of {', '.join(SOURCE_ROLES)})")
        if role in out:
            raise UsageError(f"--source names {role} twice")
        out[role] = sha256
    return out


def _lineage(value: Optional[str]):
    """The ``--lineage`` given, read by the record's own rules (`parse_lineage`)."""
    from src.kg.package_format import PackageRefused, parse_lineage

    if value is None:
        return ()
    try:
        return parse_lineage(value.encode("utf-8"))
    except PackageRefused as exc:
        raise UsageError(f"--lineage is not a lineage: {exc.words}") from None
    except UnicodeEncodeError:
        raise UsageError("--lineage is not a lineage: it is not text") from None


def _request(args: argparse.Namespace):
    """The export the command line names.

    Raises:
        UsageError: an argument this command cannot act on.
    """
    from src.evaluation.package_transfer import ExportRequest
    from src.kg.package_format import package_name_problem

    for flag, folder in (("--transfer-dir", args.transfer_dir),
                         ("--workspace-dir", args.workspace_dir)):
        if folder is not None and (not folder.is_absolute() or not folder.is_dir()):
            raise UsageError(f"{flag} {folder} is not an absolute path to a folder")
    problem = package_name_problem(args.name)
    if problem is not None:
        raise UsageError(f"--name {args.name[:80]!r} cannot name a package: {problem}")
    if not _DIGEST.fullmatch(args.fingerprint):
        raise UsageError("--fingerprint is not a SHA-256 (64 lowercase hex digits)")
    sources = _sources(args.source)
    if sources and args.sources_dir is not None and not args.sources_dir.is_absolute():
        raise UsageError("--source needs --sources-dir, an absolute path")
    if args.registry is not None and not args.results:
        raise UsageError("--results and --registry go together")
    if args.registry is not None and not args.registry.is_absolute():
        raise UsageError(f"--registry {args.registry} is not an absolute path")
    transfer_dir = _folder(KEY_TRANSFER_DIR, args.transfer_dir, "--transfer-dir")
    workspace_dir = args.workspace_dir or _listed_workspace(args.workspace_name)
    sources_dir = _folder(KEY_SOURCES_DIR, args.sources_dir, "--sources-dir") if sources else None
    registry = args.registry
    if args.results and registry is None:
        registry = _folder(KEY_REGISTRY, None, "--registry")
    _kept_apart(args, {KEY_TRANSFER_DIR: transfer_dir, KEY_SOURCES_DIR: sources_dir,
                       KEY_REGISTRY: registry}, workspace_dir)
    if args.job_id is None:
        from src.api.services.training_manager import training_manager

        job_id = training_manager.new_job_id("package_export")
    else:
        job_id = args.job_id
    if not _JOB_ID.fullmatch(job_id):
        raise UsageError(f"--job-id {job_id[:80]!r} is not a plain job id")
    return ExportRequest(
        transfer_dir=transfer_dir, device=args.device, name=args.name,
        contents=args.contents, workspace_dir=workspace_dir,
        workspace_name=args.workspace_name, fingerprint=args.fingerprint,
        runs=_runs(args.run), model=_model(args.model),
        sources_dir=sources_dir, sources=sources, job_id=job_id,
        lineage=_lineage(args.lineage), registry=registry)


def _folder(key: str, given: Optional[Path], flag: str) -> Path:
    """**A data folder of this export** (DLU round 2, 2026-12-09), by the
    shared resolution (`server_settings.command_folder`): the folder `flag`
    names, checked by that folder's own rule (the transfer and source files
    folders outside the repository, as the server's), else the one in effect
    (its SHEPHERD_* variable set for this command, else the one saved in
    Settings › Data locations). The service always passes the flags, so a
    job's child reads no setting.

    Raises:
        UsageError: the folder named is refused, or none is named and none
            is set (or the one set is refused): nothing was done.
    """
    from src.config.server_settings import DirectoryRefused, command_folder

    try:
        return command_folder(key, given, flag=flag)
    except DirectoryRefused as exc:
        said = str(exc).rstrip().rstrip(".")
        raise UsageError(f"{flag} {given}: {said}" if given is not None else said) from None


def _kept_apart(args: argparse.Namespace, folders: dict[str, Path | None],
                workspace_dir: Path) -> None:
    """**This export's folders kept apart as Settings keeps them** (Codex's
    review of 4b0e5b83, B3, 2026-12-15; `server_settings.command_folders_apart`):
    the transfer folder from the source files folder and the registry it
    reads, and from the workspaces, import, source files and registry folders
    in effect; the source files folder from the registry, and from the
    workspaces and transfer folders in effect. So ``--transfer-dir`` naming the
    workspaces folder no longer lists the package as a workspace. Since
    Codex's recheck of 116ce00c (2026-12-15) the transfer folder is also kept
    apart from the workspace exported, `workspace_dir` (``--workspace-dir``,
    else the one listed as ``--workspace-name`` in the workspaces folder in
    effect), so a package is never written inside the workspace it carries
    while the workspaces folder in effect is elsewhere. A job the runner
    started compares the folders it is given and reads no setting: the service
    kept them apart when it started it (`start_data_job`). **Only the runner's
    proof counts** (`job_progress.started_by_runner`; the owner's decision D3,
    2026-12-16): a ``--progress-file`` given by hand proves nothing and is
    compared in effect, exit 2 as without it (BACKLOG 107).

    Raises:
        UsageError: two of them overlap; nothing was done.
    """
    from src.config.server_settings import IN_EFFECT, DirectoryRefused, command_folders_apart
    from src.utils.job_progress import started_by_runner

    given = {KEY_TRANSFER_DIR: ("--transfer-dir", args.transfer_dir),
             KEY_SOURCES_DIR: ("--sources-dir", args.sources_dir),
             KEY_REGISTRY: ("--registry", args.registry)}
    try:
        command_folders_apart(
            folders, flags={key: flag for key, (flag, value) in given.items()
                            if value is not None},
            in_effect=not (args.progress_file is not None
                           and started_by_runner(args.progress_file)),
            workspace=(workspace_dir, "--workspace-dir" if args.workspace_dir is not None
                       else IN_EFFECT))
    except DirectoryRefused as exc:
        raise UsageError(str(exc).rstrip().rstrip(".")) from None


def _listed_workspace(name: str) -> Path:
    """The workspace the server lists as `name` (``--workspace-name``) in the
    workspaces folder in effect (`server_lists.resolve_workspace`, the lookup
    the Export form's own start uses), for a run by hand that gives no
    ``--workspace-dir``.

    Raises:
        UsageError: no workspaces folder is in effect, or it lists no such
            workspace: nothing was done.
    """
    from src.api.services.server_lists import ServerListRefused, resolve_workspace

    try:
        return resolve_workspace(name)
    except ServerListRefused as exc:
        raise UsageError(f"--workspace-dir is not given, and --workspace-name {name[:80]!r}: "
                         f"{str(exc).rstrip().rstrip('.')}") from None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    from src.utils.job_progress import JobOrphaned, JobProgress

    try:
        # First, before the staging and the long work: a cancel the runner
        # held while this command started is taken here.
        progress = JobProgress(args.progress_file)
        from src.utils.logger import job_logging

        job_logging("%(asctime)s - %(name)s - %(levelname)s - %(message)s", stream=sys.stderr)
        try:
            request = _request(args)
        except UsageError as exc:
            print(f"export_package: {exc}. Nothing was done.", file=sys.stderr, flush=True)
            return EXIT_USAGE
        from src.evaluation.package_transfer import (
            TransferRefused,
            export_package,
            record_refusal,
            refusal_words,
            unnamed_refusal,
        )
        from src.utils.file_modes import size_words

        print(f"Exporting {request.name} into {request.transfer_dir} (job {request.job_id}).",
              flush=True)
        try:
            try:
                result = export_package(request, progress=progress)
            except OSError as exc:
                # One no words of the job name: by its class, its text logged, never printed
                # (N3 fix round 5, P5-2: "Not exported: <strerror>." was the job's last words).
                raise unnamed_refusal(exc, "export") from None
        except TransferRefused as exc:
            print(f"Not exported: {refusal_words(exc)}", file=sys.stderr, flush=True)
            record_refusal(progress, exc)
            return EXIT_REFUSED
    except KeyboardInterrupt:
        print("Cancelled: no package was written, and this job's files were removed.",
              file=sys.stderr, flush=True)
        return EXIT_CANCELLED
    except JobOrphaned as exc:
        print(f"Stopped: {exc}; no package was written, and this job's files were removed.",
              file=sys.stderr, flush=True)
        return EXIT_CANCELLED
    where = "on this server's own disk" if result.own_disk else "on the drive"
    print(f"Exported {result.path.name} {where}: {size_words(result.size_bytes)}, each file "
          "read back and checked.", flush=True)
    if request.registry is not None:
        print(_results_said(result), flush=True)
    return EXIT_PUBLISHED


def _results_said(result) -> str:
    """The test results an export carried, and what stayed here by cause (I.2.3)."""
    reports = len(result.results.reports) if result.results is not None else 0
    versions = len(result.results.versions) if result.results is not None else 0
    line = (f"Test results: {reports} carried, measured on {versions} data "
            f"version{'' if versions == 1 else 's'}." if reports else
            "Test results: none is kept here for the models it carries.")
    unchecked = result.staying.get("unchecked", 0)
    not_kept = result.staying.get("not_kept", 0)
    if unchecked:
        line += f" {unchecked} stayed here: it does not pass its checks." if unchecked == 1 \
            else f" {unchecked} stayed here: they do not pass their checks."
    if not_kept:
        line += f" {not_kept} more {'has' if not_kept == 1 else 'have'} no kept report and " \
                f"{'stays' if not_kept == 1 else 'stay'} here."
    return line


if __name__ == "__main__":
    sys.exit(main())
