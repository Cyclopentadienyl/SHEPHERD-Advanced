#!/usr/bin/env python3
"""
Export a package: a workspace, or a model with its workspace, into the transfer folder
====================================================================================
`docs/working/packages/SPEC.md` §B (the package round, 2026-12-01). The one
export (`src.evaluation.package_transfer.export_package`) as a command: the job
runner starts it as the data job ``package_export`` (Datasets › Workspaces'
Export…, Models' Export with its workspace…), and an operator can run it by
hand. It reads no settings: the service resolved every path once::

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
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
    parser.add_argument("--transfer-dir", required=True, type=Path,
                        help="the transfer folder (absolute; it must exist)")
    parser.add_argument("--device", required=True, type=int,
                        help="the transfer folder's device number as the service read it")
    parser.add_argument("--name", required=True, help="the package's folder name")
    parser.add_argument("--contents", required=True, choices=("workspace", "model"),
                        help="what the package holds")
    parser.add_argument("--workspace-dir", required=True, type=Path,
                        help="the workspace exported (absolute)")
    parser.add_argument("--workspace-name", required=True, help="the workspace's listed name")
    parser.add_argument("--fingerprint", required=True,
                        help="the SHA-256 of the workspace's split_manifest.json, as listed")
    parser.add_argument("--run", action="append", default=[], metavar="LAYOUT/RUN",
                        help="a run of a model package (the model's and its ancestors')")
    parser.add_argument("--model", default=None, metavar="LAYOUT/RUN/FILE=SHA256",
                        help="the checkpoint chosen, with its SHA-256 as listed")
    parser.add_argument("--sources-dir", default=None, type=Path,
                        help="the source files folder (absolute), with --source")
    parser.add_argument("--source", action="append", default=[], metavar="ROLE=SHA256",
                        help="a source file carried, by its role and digest")
    parser.add_argument("--lineage", default=None, metavar="JSON",
                        help="the runs the model was trained from that do not travel, base "
                             "first (a model package)")
    parser.add_argument("--results", action="store_true",
                        help="carry the test results of the carried checkpoints (with "
                             "--registry)")
    parser.add_argument("--registry", default=None, type=Path,
                        help="the results registry (absolute), with --results")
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
        if not folder.is_absolute() or not folder.is_dir():
            raise UsageError(f"{flag} {folder} is not an absolute path to a folder")
    problem = package_name_problem(args.name)
    if problem is not None:
        raise UsageError(f"--name {args.name[:80]!r} cannot name a package: {problem}")
    if not _DIGEST.fullmatch(args.fingerprint):
        raise UsageError("--fingerprint is not a SHA-256 (64 lowercase hex digits)")
    sources = _sources(args.source)
    if sources and (args.sources_dir is None or not args.sources_dir.is_absolute()):
        raise UsageError("--source needs --sources-dir, an absolute path")
    if args.results != (args.registry is not None):
        raise UsageError("--results and --registry go together")
    if args.registry is not None and not args.registry.is_absolute():
        raise UsageError(f"--registry {args.registry} is not an absolute path")
    if args.job_id is None:
        from src.api.services.training_manager import training_manager

        job_id = training_manager.new_job_id("package_export")
    else:
        job_id = args.job_id
    if not _JOB_ID.fullmatch(job_id):
        raise UsageError(f"--job-id {job_id[:80]!r} is not a plain job id")
    return ExportRequest(
        transfer_dir=args.transfer_dir, device=args.device, name=args.name,
        contents=args.contents, workspace_dir=args.workspace_dir,
        workspace_name=args.workspace_name, fingerprint=args.fingerprint,
        runs=_runs(args.run), model=_model(args.model),
        sources_dir=args.sources_dir if sources else None, sources=sources, job_id=job_id,
        lineage=_lineage(args.lineage), registry=args.registry)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    from src.utils.job_progress import JobOrphaned, JobProgress

    try:
        # First, before the staging and the long work: a cancel the runner
        # held while this command started is taken here.
        progress = JobProgress(args.progress_file)
        logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        try:
            request = _request(args)
        except UsageError as exc:
            print(f"export_package: {exc}. Nothing was done.", file=sys.stderr, flush=True)
            return EXIT_USAGE
        from src.evaluation.package_transfer import (
            TransferRefused,
            export_package,
            record_refusal,
        )
        from src.utils.file_modes import size_words

        print(f"Exporting {request.name} into {request.transfer_dir} (job {request.job_id}).",
              flush=True)
        try:
            result = export_package(request, progress=progress)
        except TransferRefused as exc:
            print(f"Not exported: {exc.words}", file=sys.stderr, flush=True)
            record_refusal(progress, exc)
            return EXIT_REFUSED
        except OSError as exc:
            print(f"Not exported: {exc.strerror or exc}.", file=sys.stderr, flush=True)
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
