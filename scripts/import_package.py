#!/usr/bin/env python3
"""
Import a package from the transfer folder into this server
=========================================================
`docs/working/packages/SPEC.md` §C (the package round, 2026-12-01). The one
import (`src.evaluation.package_transfer.import_package`) as a command: the
job runner starts it as the data job ``package_import`` (Datasets ›
Workspaces' Import package…), and an operator can run it by hand. Run by the
service it reads no settings: the service resolved every path once::

    python scripts/import_package.py --package-dir /media/shepherd/STICK/demo-20261201 \\
        --manifest-sha256 <sha256 of its shepherd-package.json, as previewed> \\
        --device 2049 --workspaces-root /srv/shepherd/workspaces \\
        (--name demo | --into demo) [--sources-dir /srv/shepherd/sources] \\
        [--registry /srv/shepherd/registry]

**Run by hand, ``--workspaces-root`` may be left out** (DLU round 2,
2026-12-09): the folder is then the workspaces folder in effect, read by the
shared resolution (`server_settings.command_folder`: SHEPHERD_WORKSPACES_ROOT
set for this command, else the folder saved in Settings › Data locations);
with neither, refused (exit 2) naming the setting and the flag. ``--sources-dir``
and ``--registry`` keep their meaning: left out, nothing of that kind is added
(the service leaves them out for an unticked box or no usable folder). A
``--sources-dir`` given is checked by the source files folder's own rule
(absolute, existing, outside the repository, as the server's), and since
2026-12-15 a ``--registry`` given by the registry's (B6). The folders an
import uses are kept apart as Settings keeps them (`KEPT_APART`, B3,
2026-12-15): an overlap is refused (exit 2) before anything is written.

``--name`` makes a new workspace of that name; ``--into`` adds to the
workspace of that name, which holds the same dataset. Without
``--sources-dir`` the package's source files are not added (the workspace and
its models are). Without ``--registry`` (Datasets' "Add its test results and
test data" unticked, or no usable results registry) the package's test
results are not added and nothing under a registry is opened; with it, each
is checked by the registry's own readers, added or not, and one that fails
its check fails the import (SPEC I.3.3, decision 6). ``--device`` binds the
drive the preview read; without it (by hand) the drive is not bound. Every
file the package lists is read and hashed against its record before anything
is copied (I.3.2).

**As a data job** the runner appends ``--job-id`` and ``--progress-file``;
the command builds its `JobProgress` before anything else. What it owns:
``<root>/.build-<job_id>`` (a new workspace), ``<root>/<into>/.incoming/<job_id>``
(a reused one), ``<sources>/.incoming/<job_id>`` (the acquisition's) and
``<registry>/.incoming/<job_id>`` (the test results' staging, with
``--registry``), each removed on every way out but its publish; the last is
removed by the import itself on every way out, a run by hand included
(`package_results.owned_staging`). Run by hand, without ``--job-id``, it
takes an id of the runner's own form.

**What it prints.** What was added and what was here already, a line per
source file not kept, the test results added and here already with a line
for each one not added or not registered, or a refusal's words on stderr
after "Not imported: " (§C.3, I.3.7), the last line, its reason also said in
the job's progress (`package_transfer.record_refusal`, so a page chooses the next
step by it).

Exit status: 0 the workspace and every run added or here already, even with a
source file or a test result not added; 1 the package, a file's bytes, its
workspace, a run or its test results refused (all are checked before any
source file is added, so nothing of such a package is added, but for the
source files kept before a received file whose bytes were not the record's),
or a run of its name that appeared at the publish, said by name, with what
was added; 2 an argument this command
cannot act on, nothing done; 130 cancelled (SIGINT) or stopped because the
service that started it is gone (`JobOrphaned`): what was committed before
stays, nothing more is.

Module: scripts/import_package.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional, Sequence

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config.deployment_settings import (  # noqa: E402 - after the path is set
    KEY_REGISTRY,
    KEY_SOURCES_DIR,
    KEY_WORKSPACES_ROOT,
)

#: Exit statuses (module docstring).
EXIT_IMPORTED, EXIT_REFUSED, EXIT_USAGE, EXIT_CANCELLED = 0, 1, 2, 130

_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_WORDS = {"mondo": "MONDO", "hpo": "HPO", "phenotype_hpoa": "Disease annotations",
          "genes_to_phenotype": "Gene annotations"}


class UsageError(ValueError):
    """An argument this command cannot act on; nothing was done."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import a package from the transfer folder into this server.")
    parser.add_argument("--package-dir", required=True, type=Path,
                        help="the package's folder in the transfer folder (absolute)")
    parser.add_argument("--manifest-sha256", required=True,
                        help="the SHA-256 of its record as the preview read it")
    parser.add_argument("--device", default=None, type=int,
                        help="the transfer folder's device number as the service read it")
    parser.add_argument("--workspaces-root", default=None, type=Path,
                        help="the workspaces folder (absolute). Omitted, the workspaces folder "
                             "in effect (Settings › Data locations, or SHEPHERD_WORKSPACES_ROOT "
                             "set for this command); with neither, nothing is done")
    into = parser.add_mutually_exclusive_group(required=True)
    into.add_argument("--name", default=None, help="a new workspace's name")
    into.add_argument("--into", default=None,
                      help="the workspace here that holds the same dataset")
    parser.add_argument("--sources-dir", default=None, type=Path,
                        help="the source files folder (absolute); without it no source "
                             "file is added")
    parser.add_argument("--registry", default=None, type=Path,
                        help="the results registry (absolute); without it no test result "
                             "is added and no registry is opened")
    parser.add_argument("--job-id", default=None,
                        help="names this job's staging (the runner gives it)")
    parser.add_argument("--progress-file", default=None, type=Path,
                        help="where this job reports its progress (the runner gives it)")
    return parser


def _request(args: argparse.Namespace):
    """The import the command line names.

    Raises:
        UsageError: an argument this command cannot act on.
    """
    from src.evaluation.package_transfer import ImportRequest

    for flag, folder in (("--package-dir", args.package_dir),
                         ("--workspaces-root", args.workspaces_root)):
        if folder is not None and not folder.is_absolute():
            raise UsageError(f"{flag} {folder} is not an absolute path")
    if args.workspaces_root is not None and not args.workspaces_root.is_dir():
        raise UsageError(f"--workspaces-root {args.workspaces_root} is not a folder")
    workspaces_root = _named_folder(KEY_WORKSPACES_ROOT, args.workspaces_root,
                                    "--workspaces-root")
    if args.sources_dir is not None and not args.sources_dir.is_absolute():
        raise UsageError(f"--sources-dir {args.sources_dir} is not an absolute path")
    sources_dir = (_named_folder(KEY_SOURCES_DIR, args.sources_dir, "--sources-dir")
                   if args.sources_dir is not None else None)
    if args.registry is not None and not args.registry.is_absolute():
        raise UsageError(f"--registry {args.registry} is not an absolute path")
    # The registry named is held to the registry's own rule, as the one in
    # Settings is (B6, O-R2-2, 2026-12-15): until then only its being absolute
    # was checked, and one inside the repository was taken.
    registry = (_named_folder(KEY_REGISTRY, args.registry, "--registry")
                if args.registry is not None else None)
    _kept_apart(args, {KEY_WORKSPACES_ROOT: workspaces_root, KEY_SOURCES_DIR: sources_dir,
                       KEY_REGISTRY: registry})
    if not _DIGEST.fullmatch(args.manifest_sha256):
        raise UsageError("--manifest-sha256 is not a SHA-256 (64 lowercase hex digits)")
    if args.job_id is None:
        from src.api.services.training_manager import training_manager

        job_id = training_manager.new_job_id("package_import")
    else:
        job_id = args.job_id
    if not _JOB_ID.fullmatch(job_id):
        raise UsageError(f"--job-id {job_id[:80]!r} is not a plain job id")
    return ImportRequest(package_dir=args.package_dir, manifest_sha256=args.manifest_sha256,
                         device=args.device, workspaces_root=workspaces_root,
                         name=args.name, into=args.into, sources_dir=sources_dir,
                         job_id=job_id, registry=registry)


def _named_folder(key: str, given: Optional[Path], flag: str) -> Path:
    """**A data folder of this import** (DLU round 2, 2026-12-09), by the
    shared resolution (`server_settings.command_folder`): the folder `flag`
    names, checked by that folder's own rule (the source files folder and,
    since 2026-12-15, the registry outside the repository, as the server's),
    else the one in effect (its SHEPHERD_* variable set for this command,
    else the one saved in Settings › Data locations) -- for
    ``--workspaces-root`` only: a ``--sources-dir`` or ``--registry`` left out
    adds nothing of its kind. The service always passes the flags it means,
    so a job's child reads no setting.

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


def _kept_apart(args: argparse.Namespace, folders: dict) -> None:
    """**This import's folders kept apart as Settings keeps them** (Codex's
    review of 4b0e5b83, B3, 2026-12-15; `server_settings.command_folders_apart`):
    the source files folder from the workspaces folder (named or in effect)
    and the registry (named, else the one in effect), so ``--sources-dir``
    naming the workspaces folder no longer adds its files there as a
    workspace; and (Codex's recheck of 116ce00c, 2026-12-15) the workspaces
    folder from the source files and transfer folders in effect when no flag
    names them, so ``--workspaces-root`` naming the source files folder no
    longer publishes the workspace among its files. The folder in effect is
    only compared: a ``--sources-dir`` or ``--registry`` left out still adds
    nothing. A job the runner started compares the folders it is given and
    reads no setting: the service kept them apart when it started it
    (`start_data_job`). **Only the runner's proof counts**
    (`job_progress.started_by_runner`; the owner's decision D3, 2026-12-16): a
    ``--progress-file`` given by hand proves nothing and is compared in effect,
    exit 2 as without it (BACKLOG 107).

    Raises:
        UsageError: two of them overlap; nothing was done.
    """
    from src.config.server_settings import DirectoryRefused, command_folders_apart
    from src.utils.job_progress import started_by_runner

    given = {KEY_WORKSPACES_ROOT: ("--workspaces-root", args.workspaces_root),
             KEY_SOURCES_DIR: ("--sources-dir", args.sources_dir),
             KEY_REGISTRY: ("--registry", args.registry)}
    try:
        command_folders_apart(
            folders, flags={key: flag for key, (flag, value) in given.items()
                            if value is not None},
            in_effect=not (args.progress_file is not None
                           and started_by_runner(args.progress_file)))
    except DirectoryRefused as exc:
        raise UsageError(str(exc).rstrip().rstrip(".")) from None


def _said(result) -> list:
    """The import's outcome as lines: the workspace, its runs, the sources."""
    added = [run for run in result.runs if run[2] == "added"]
    here = [run for run in result.runs if run[2] == "already_here"]
    not_added = [run for run in result.runs if run[2] not in ("added", "already_here")]
    kept = [source for source in result.sources if source[1] == "added"]
    lines = [f"Imported into {'a new workspace, ' if result.created else ''}{result.workspace}: "
             f"{len(added)} model run(s) added, {len(here)} here already; "
             f"{len(kept)} source file(s) added; gene fixture {result.fixture}."]
    lines += [f"Run {name}: not added." for _layout, name, _state in not_added]
    lines += [f"{_WORDS.get(role, role)}: not kept. {why}" for role, state, why in result.sources
              if state == "not_kept"]
    # A source kept here whose read the system refused (N3 fix round 4, P4-5): not added, in
    # the store's words, never "not kept".
    lines += [f"{_WORDS.get(role, role)}: not added. {why}" for role, state, why in result.sources
              if state == "not_added"]
    if result.results:
        added = sum(1 for row in result.results if row[2] == "added")
        here = sum(1 for row in result.results if row[2] == "already_here")
        lines.append(f"Test results: {added} added, {here} here already.")
        for label, run_id, state, why in result.results:
            if state == "not_added":
                lines.append(f"Test result {label}/{run_id}: not added. {why}")
            elif why and "not registered" in why:
                lines.append(f"Test result {label}/{run_id}: {why}.")
    return lines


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
            print(f"import_package: {exc}. Nothing was done.", file=sys.stderr, flush=True)
            return EXIT_USAGE
        from src.evaluation.package_transfer import (
            TransferRefused,
            import_package,
            record_refusal,
            refusal_words,
            unnamed_refusal,
        )

        print(f"Importing {request.package_dir.name} (job {request.job_id}).", flush=True)
        try:
            try:
                result = import_package(request, progress=progress)
            except OSError as exc:
                # One no words of the job name: by its class, its text logged, never printed
                # (N3 fix round 5, P5-2: "Not imported: <strerror>." was the job's last words).
                raise unnamed_refusal(exc, "import") from None
        except TransferRefused as exc:
            print(f"Not imported: {refusal_words(exc)}", file=sys.stderr, flush=True)
            record_refusal(progress, exc)
            return EXIT_REFUSED
    except KeyboardInterrupt:
        print("Cancelled: nothing more was added, and this job's unfinished files were removed.",
              file=sys.stderr, flush=True)
        return EXIT_CANCELLED
    except JobOrphaned as exc:
        print(f"Stopped: {exc}; nothing more was added, and this job's unfinished files were "
              "removed.", file=sys.stderr, flush=True)
        return EXIT_CANCELLED
    for line in _said(result):
        print(line, flush=True)
    refused = any(state not in ("added", "already_here") for _l, _n, state in result.runs)
    return EXIT_REFUSED if refused else EXIT_IMPORTED


if __name__ == "__main__":
    sys.exit(main())
