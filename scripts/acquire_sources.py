#!/usr/bin/env python3
"""
Get source files into the source store
======================================
The Datasets round (T02; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.6). The one acquisition (`src.kg.acquire`) as a command: Datasets ›
Sources runs it as a data job (its **Get**), and an operator can run it by
hand. Each ``ROLE=SOURCE`` names one source file a build reads
(``mondo``, ``hpo``, ``phenotype_hpoa``, ``genes_to_phenotype``) and where it
comes from::

    python scripts/acquire_sources.py --sources-dir /srv/shepherd/sources \\
        mondo=default hpo=default \\
        phenotype_hpoa=https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa \\
        genes_to_phenotype=/srv/shepherd/intake/genes_to_phenotype.txt

**The folder** (DLU round 2, 2026-12-09): ``--sources-dir DIR``, checked as
the server checks its own (absolute, an existing directory outside the
repository), or, omitted, the source files folder in effect: SHEPHERD_SOURCES_DIR
set for this command, else the one saved in Settings › Data locations
(`server_settings.command_folder`, the server's own reader). With neither the
command is refused (exit 2), naming the setting and the flag; no folder is
assumed. The service always passes the flag, so a job's child reads no
setting for it. Since 2026-12-15 (B3) a folder named is also kept apart from
the workspaces folder and the results registry in effect, as Settings keeps
it (`server_settings.command_folders_apart`), and since Codex's recheck of
116ce00c (2026-12-15) from the transfer folder in effect: an overlap is
refused (exit 2) before anything is written; a job the service started keeps
the service's check and reads no setting.

SOURCE is

- an ``http``/``https`` URL, with no user name, password, query or fragment
  (`src.config.kg_sources.check_source_url`); repeat the role for fallbacks,
  tried in order;
- ``default``: the URLs configured for the role (Datasets › Sources, else the
  legacy ``configs/deployment.yaml``, else the built-in list), read once at
  the start, with the deployment's allowed hosts; every configured URL is
  checked by the same rule, so one that carries credentials is refused. The
  service never passes ``default``: it resolves the URLs itself and passes
  them, so a job's child never reads settings;
- an absolute path. A stored file's path
  (``<sources-dir>/<role>/<sha256>/<name>``) is a Check, which re-verifies a
  file that has no receipt and adds one of unknown origin; a path in the
  folder's own staging (``<sources-dir>/.incoming/``, a job's or what the
  retired browser receiver left) is refused, nothing done; any other path is
  copied, read once while hashed, and recorded as an import-folder file.

``--allowed-host HOST`` admits an in-house mirror that the destination rule
would otherwise refuse (the deployment's ``ontology.allowed_hosts``, which the
service passes from its own reading).

``--release ROLE=RELEASE`` (repeatable; KG K01 commit 4, BACKLOG 123,
2026-12-20; the K01-K03 design, D1.6) is a **release Get**: ``RELEASE`` is
``YYYY-MM-DD``, checked before it names anything, and that role takes exactly
one SOURCE, a URL, or ``default`` for the configured source's release address
(`src.ontology.settings.release_address`; a configured URL the table does not
know is refused). One address, never a fallback: a second SOURCE is refused
(exit 2). The file is kept only when it declares that release, or declares
nothing at all (its receipt then says ``requested``); another release, or a
declaration that is not read as a release, is refused and nothing is kept.

*2026-12-02, the owner's rule of 2026-12-01 (no file comes from the browser):*
a path in this job's staging was read as a file sent from the browser, which
the service put there, and ``--name ROLE=NAME`` gave its original name; both
are retired with the browser upload. Such a path is refused now, never
recorded as an import-folder file, and ``--name`` is no argument.

Items run one after another, in role order; each is published only when it
reads as its role, with a receipt. Nothing printed names a credential or a
signed query: every URL is said through `strip_credentials`.

**As a data job** (`TrainingManager.start_data_job`, INTERFACE_SPEC §2.7) the
runner appends ``--job-id`` and ``--progress-file``. The command builds its
`JobProgress` before anything else (the runner starts it with SIGINT held, and
a cancel that came while it started is taken there), reports each role's
stage, bytes and level through it, checks that its service still runs
immediately before each publish (`src.kg.acquire`), and once the batch is over
ignores SIGINT: nothing more can be published, so a cancel that comes later
changes nothing. A batch that kept every file writes the stage ``published``
(`job_progress.PUBLISHED`), its commit point, so a service that dies after it
reads the job as complete. Run by hand, without ``--job-id``, it takes an id
from the runner's own form (`TrainingManager.new_job_id`).

Exit status: 0 every item kept; 1 an item was not kept (the others were); 2 an
argument or a settings error, nothing done; 130 cancelled (SIGINT), or
stopped because the service that started it is gone (`JobOrphaned`): nothing
more is published, the job's staging is removed, and what was kept before
stays.

Module: scripts/acquire_sources.py
"""
from __future__ import annotations

import argparse
import re
import signal
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config.kg_sources import (  # noqa: E402
    MAX_URLS_PER_ROLE,
    RELEASE_TEXT,
    SOURCE_ROLES,
    check_source_url,
)

#: Exit statuses (module docstring).
EXIT_KEPT, EXIT_NOT_KEPT, EXIT_USAGE, EXIT_CANCELLED = 0, 1, 2, 130

#: A job id names a directory and a receipt: one plain component.
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_WORDS = {"mondo": "MONDO", "hpo": "HPO", "phenotype_hpoa": "Disease annotations",
          "genes_to_phenotype": "Gene annotations"}


class UsageError(ValueError):
    """An argument this command cannot act on; nothing was done."""


def _pairs(values: Sequence[str], what: str) -> List[Tuple[str, str]]:
    out = []
    for value in values:
        role, sep, rest = value.partition("=")
        if not sep or not rest:
            raise UsageError(f"{value!r} is not {what} (ROLE=…)")
        if role not in SOURCE_ROLES:
            raise UsageError(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
        out.append((role, rest))
    return out


def _in_staging(root: Path, path: Path) -> bool:
    """Whether `path` is inside the folder's own staging, ``<root>/.incoming/``,
    as written or once its links are followed."""
    incoming = root / ".incoming"
    if incoming in path.parents:
        return True
    try:
        return incoming.resolve() in path.resolve().parents
    except (OSError, RuntimeError):
        return False


def _method_of(root: Path, role: str, path: Path) -> str:
    """How a path is acquired, by where it is (module docstring).

    Raises:
        UsageError: a path in the folder's own staging (``.incoming``): a job's,
            or what the retired browser receiver left, never a source to copy.
    """
    if _in_staging(root, path):
        raise UsageError(f"{role}={path}: a file in the source files folder's own staging "
                         "(.incoming) is not a source: place it in the import folder")
    if path.parent.parent == root / role and _DIGEST.fullmatch(path.parent.name):
        return "adopted"
    return "server_file"


def releases(values: Sequence[str]) -> dict[str, str]:
    """The ``--release ROLE=RELEASE`` arguments, each release ``YYYY-MM-DD``
    (`kg_sources.RELEASE_TEXT`), checked before it names anything (K01 commit 4).

    Raises:
        UsageError: a malformed argument, a release that is not ``YYYY-MM-DD``,
            or a role given two releases.
    """
    out: dict[str, str] = {}
    for role, release in _pairs(values, "a release"):
        if not RELEASE_TEXT.fullmatch(release):
            raise UsageError(f"--release {role}={release[:40]!r}: a release is written YYYY-MM-DD")
        if role in out:
            raise UsageError(f"--release names {role} twice; a Get fetches one release of a role")
        out[role] = release
    return out


def plan(argv_items: Sequence[str], *, root: Path,
         release: dict[str, str] | None = None) -> Tuple[list, bool]:
    """The batch the ``ROLE=SOURCE`` arguments name, and whether one of them is
    ``default`` (the configured URLs, read once by `main`). A role in `release`
    is a release Get (K01 commit 4): exactly one SOURCE, a URL or ``default``.

    Raises:
        UsageError: a malformed item, a credential in a URL, a role given two
            kinds of source, a relative path, or a path in the folder's own
            staging; a release of a role no SOURCE names, given more than one
            SOURCE (never a fallback), or a file.
    """
    from src.kg.acquire import AcquireItem

    release = dict(release or {})
    by_role: Dict[str, List[str]] = {}
    for role, source in _pairs(argv_items, "a source"):
        by_role.setdefault(role, []).append(source)
    unnamed = [role for role in release if role not in by_role]
    if unnamed:
        raise UsageError(f"--release names {unnamed[0]}, which no ROLE=SOURCE gets")
    items, defaults = [], False
    for role in SOURCE_ROLES:
        sources = by_role.get(role)
        if not sources:
            continue
        asked = release.get(role)
        if asked is not None:
            if len(sources) != 1:
                raise UsageError(f"{role} is given {len(sources)} sources with --release; a release "
                                 "is fetched from one address, never a fallback")
            if sources != ["default"] and not sources[0].lower().startswith(("http://", "https://")):
                raise UsageError(f"{role}: a release is fetched from an address (a URL, or default), "
                                 "not from a file")
        if sources == ["default"]:
            items.append(AcquireItem(role=role, method="download", release=asked))
            defaults = True
            continue
        if all(s.lower().startswith(("http://", "https://")) for s in sources):
            if len(sources) > MAX_URLS_PER_ROLE:
                raise UsageError(f"{role} lists {len(sources)} URLs; at most {MAX_URLS_PER_ROLE}")
            try:
                urls = tuple(check_source_url(s) for s in sources)
            except ValueError as exc:
                raise UsageError(f"the URL for {role} is refused: {exc}") from None
            items.append(AcquireItem(role=role, method="download", urls=urls, release=asked))
            continue
        if len(sources) != 1:
            raise UsageError(f"{role} is given more than one source and they are not all URLs; "
                             "give one file, or URLs in the order to try them")
        path = Path(sources[0])
        if not path.is_absolute():
            raise UsageError(f"{role}={sources[0]}: a file is named by its absolute path")
        items.append(AcquireItem(role=role, method=_method_of(root, role, path), path=path))
    return items, defaults


def _configured(items: list) -> Tuple[list, Tuple[str, ...]]:
    """`items` with each ``default`` role's configured URLs, and the allowed
    hosts, from one reading of the settings; every URL checked by the
    source-URL rule, so a legacy YAML URL with credentials is refused."""
    from dataclasses import replace

    from src.ontology.settings import load_ontology_settings, release_address

    settings = load_ontology_settings()
    out = []
    for item in items:
        if item.method == "download" and not item.urls:
            urls = settings.urls_for(item.role)
            if not urls:
                raise UsageError(f"no URL is configured for {item.role}")
            if item.release is not None:
                # A release Get of the configured source: the one address the table gives for
                # the URL a latest Get tries first (K01 commit 4), never a fallback.
                address = release_address(item.role, urls[0], item.release)
                if address is None:
                    raise UsageError(f"the configured {_WORDS[item.role]} source names no release "
                                     f"address; give the release's address ({item.role}=URL)")
                urls = (address,)
            try:
                checked = tuple(check_source_url(url) for url in urls)
            except ValueError as exc:
                raise UsageError(f"the configured URL for {item.role} is refused: {exc}") from None
            item = replace(item, urls=checked)
        out.append(item)
    return out, tuple(settings.allowed_hosts)


def _say(result) -> str:
    """One item's outcome as a line. A refusal whose cause names what is in
    the way ends with the way forward the Sources page gives, from the one
    table (`source_store.way_forward`; review fix R12S-R4, 2026-12-01: the
    store's reason states the fact only, and this line had been left with the
    fact and no way forward)."""
    from src.kg.source_store import way_forward

    name = _WORDS[result.role]
    if result.kept:
        return (f"{name}: kept {result.sha256[:12]} ({result.method}, "
                f"{result.size_bytes:,} bytes)")
    said = f"{name}: not kept ({result.level}). {result.reason}"
    forward = way_forward(result.cause)
    return f"{said.rstrip('.')}. {forward}" if forward else said


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Get source files (ontologies and annotation files) into the source store.")
    parser.add_argument("--sources-dir", default=None, type=Path,
                        help="the source files folder (absolute; it must exist, outside the "
                             "repository). Omitted, the source files folder in effect "
                             "(Settings › Data locations, or SHEPHERD_SOURCES_DIR set for this "
                             "command); with neither, nothing is done")
    parser.add_argument("--job-id", default=None,
                        help="names this job's staging and receipts (the runner gives it)")
    parser.add_argument("--progress-file", default=None, type=Path,
                        help="where this job reports its progress (the runner gives it)")
    parser.add_argument("--allowed-host", action="append", default=[], metavar="HOST",
                        help="a host the destination rule admits although it is not public")
    parser.add_argument("--release", action="append", default=[], metavar="ROLE=RELEASE",
                        help="get that role's release YYYY-MM-DD from its one SOURCE (a URL, or "
                             "default for the configured source's release address); kept only "
                             "when the file declares that release or declares nothing")
    parser.add_argument("items", nargs="+", metavar="ROLE=SOURCE")
    args = parser.parse_args(argv)
    from src.utils.logger import job_logging

    job_logging("%(levelname)s %(name)s: %(message)s", stream=sys.stderr)

    from src.utils.job_progress import PUBLISHED, JobOrphaned, JobProgress

    try:
        # First, before the staging and the long work (module docstring): a
        # cancel the runner held while this command started is taken here.
        progress = JobProgress(args.progress_file)
        try:
            root, job_id, items, allowed = _arguments(args)
        except UsageError as exc:
            print(f"acquire_sources: {exc}. Nothing was done.", file=sys.stderr)
            return EXIT_USAGE

        from src.config.server_settings import DirectoryRefused
        from src.kg.acquire import acquire
        from src.ontology.download import DestinationPolicy

        print(f"Getting {len(items)} source file(s) into {root} (job {job_id}).", flush=True)
        try:
            results = acquire(root, items, job_id=job_id,
                              policy=DestinationPolicy(allowed_hosts=allowed), progress=progress)
        except DirectoryRefused as exc:
            # The write rule at the places the batch writes, its staging and each
            # role's folder (fix round 2 of the write rule, F9, 2026-12-16): refused
            # before anything is made, in the rule's words, exit 2 as the folder's.
            print(f"acquire_sources: {str(exc).rstrip().rstrip('.')}. Nothing was done.",
                  file=sys.stderr)
            return EXIT_USAGE
        # The batch is over: nothing more can be published, so a cancel from
        # here on changes nothing (the runner reads this exit as it is).
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        kept = all(r.kept for r in results)
        if kept:
            progress.stage(PUBLISHED)
    except KeyboardInterrupt:
        print("Cancelled: nothing more was kept, and this job's staging was removed.",
              flush=True)
        return EXIT_CANCELLED
    except JobOrphaned as exc:
        print(f"Stopped: {exc}; this job's staging was removed.", flush=True)
        return EXIT_CANCELLED
    for result in results:
        print(_say(result), flush=True)
    return EXIT_KEPT if kept else EXIT_NOT_KEPT


def _folder(given: Optional[Path]) -> Path:
    """**The source files folder** (DLU round 2, 2026-12-09), resolved by the
    shared resolution (`server_settings.command_folder`): ``--sources-dir`` as
    given, checked by the folder's own rule (outside the repository, as the
    server's), else the folder in effect (SHEPHERD_SOURCES_DIR set for this
    command, else the one saved in Settings › Data locations), with that
    reader's checks. A job's child is always given the flag.

    Raises:
        UsageError: the folder named is refused, or none is named and none is
            set (or the one set is refused): nothing was done.
    """
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.config.server_settings import DirectoryRefused, command_folder

    try:
        return command_folder(KEY_SOURCES_DIR, given, flag="--sources-dir")
    except DirectoryRefused as exc:
        said = str(exc).rstrip().rstrip(".")
        raise UsageError(f"--sources-dir {given}: {said}" if given is not None else said) \
            from None


def _kept_apart(root: Path, args: argparse.Namespace) -> None:
    """**The source files folder kept apart as Settings keeps it** (Codex's
    review of 4b0e5b83, B3, 2026-12-15; `server_settings.command_folders_apart`):
    from the workspaces folder and the results registry in effect, so
    ``--sources-dir`` naming the workspaces folder no longer lists its files
    as a workspace, and (Codex's recheck of 116ce00c, 2026-12-15) from the
    transfer folder in effect, so ``--sources-dir`` naming it keeps no file
    among the packages. A job the runner started reads no setting: the service
    kept its folder apart when it started it (`start_data_job`). **Only the
    runner's proof counts** (`job_progress.started_by_runner`: its pid is this
    process's parent, beside an open record it owns; the owner's decision D3,
    2026-12-16): a ``--progress-file`` given by hand proves nothing and is
    compared in effect, exit 2 as without it (BACKLOG 107).

    Raises:
        UsageError: it overlaps one of them; nothing was done.
    """
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.config.server_settings import DirectoryRefused, command_folders_apart
    from src.utils.job_progress import started_by_runner

    progress_file = getattr(args, "progress_file", None)
    try:
        command_folders_apart(
            {KEY_SOURCES_DIR: root},
            flags={KEY_SOURCES_DIR: "--sources-dir"} if args.sources_dir is not None else {},
            in_effect=not (progress_file is not None and started_by_runner(progress_file)))
    except DirectoryRefused as exc:
        raise UsageError(str(exc).rstrip().rstrip(".")) from None


def _arguments(args: argparse.Namespace) -> Tuple[Path, str, list, Tuple[str, ...]]:
    """The folder, the job id, the batch and the allowed hosts the command
    line names, the ``default`` roles' URLs read once from the settings.

    Raises:
        UsageError: an argument this command cannot act on, or settings that
            cannot be read; nothing was done.
    """
    root = args.sources_dir
    if root is not None and (not root.is_absolute() or not root.is_dir()):
        raise UsageError(f"--sources-dir {root} is not an absolute path to a folder")
    root = _folder(root)
    _kept_apart(root, args)
    if args.job_id is None:
        from src.api.services.training_manager import training_manager

        job_id = training_manager.new_job_id("sources")
    else:
        job_id = args.job_id
    if not _JOB_ID.fullmatch(job_id):
        raise UsageError(f"--job-id {job_id[:80]!r} is not a plain job id")
    items, defaults = plan(args.items, root=root, release=releases(getattr(args, "release", None) or ()))
    allowed = tuple(args.allowed_host)
    if defaults:
        from src.ontology.settings import OntologySettingsError

        try:
            items, configured_hosts = _configured(items)
        except OntologySettingsError as exc:
            raise UsageError(f"the settings cannot be read: {exc}") from None
        allowed = allowed + tuple(h for h in configured_hosts if h not in allowed)
    return root, job_id, items, allowed


if __name__ == "__main__":
    sys.exit(main())
