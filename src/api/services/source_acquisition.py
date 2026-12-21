"""
Getting source files: the service behind Datasets › Sources' Get and Retry
==========================================================================
The Datasets round (T02; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.6). One **Get** is one batch: the roles the operator ticked, each with its
choice, acquired by one data job (`scripts/acquire_sources.py` in the job
runner's data slot, `TrainingManager.start_data_job`) that receives, checks and
keeps each file (`src.kg.acquire`).

**The snapshot is taken once, here** (INTERFACE_SPEC §2.1): the source files
folder, each configured role's URLs (`load_ontology_settings`, read once per
batch), the deployment's allowed hosts and an import-folder file's path are
resolved when the job is started and passed in its command line; the child never reads settings. So saving another URL while a
job runs changes nothing about that job, and the next job takes the new one.
**They come from one reading of the saved settings**
(`training_manager.start_from_one_reading`; the review of `88bbccd`, DS-R2,
2026-12-01): an Apply that lands while they are resolved makes the runner
refuse the start under its lock, and the batch is resolved again from what is
then applied, so the folder the job keeps its files in is never one an Apply
answered as replaced, and its URLs never come from another generation.
**Every URL is checked where it enters** (`src.config.kg_sources.
check_source_url`), the configured ones included, so a legacy YAML URL that
carries a user name, a password, a query or a fragment is refused for a job,
and no command line, job record, progress file or log can hold a credential.

A choice is one of `CHOICES`:

- ``configured``: the role's URLs as configured now (Datasets › Sources,
  else the legacy YAML, else the built-in list);
- ``url``: one address for this batch only ("Another URL…");
- ``server_file``: a file in the import folder, by name
  (`server_lists.resolve_intake_file(kind=role)`), copied by the job;
- ``adopted``: **Check**, a stored file with no receipt, by its digest: the
  job re-verifies it and adds a receipt of unknown origin;
- ``release`` (KG K01 commit 4, BACKLOG 123, 2026-12-20; the K01-K03 design,
  D1.6): **one named release** (``YYYY-MM-DD``, checked before it names
  anything), from **one address**, never a fallback: the one given ("given"),
  or the configured source's release address (`src.ontology.settings.
  release_address`, "configured"; a configured URL the table does not know is
  refused at the plan). The child keeps the file only when it declares that
  release or declares nothing (`src.kg.acquire`). The record keeps the release,
  the address chosen and how (``address``), and the job a retry repeats
  (``retry_of``).

**No file comes from the browser** (the owner's rule of 2026-12-01: the client
sees only the web interface, and every dataset and model exists only on the
server). Until 2026-12-02 a choice ``upload`` took a file sent from the browser
by its upload id; it is retired with the browser receiver, and a Get that names
it is refused as any choice that is not one.

The job's record keeps each item's choice beside the snapshot taken from it
(`inputs`), as plain data. **Retry** is a new job, with a new id, for the
failed items of an ended job: a configured item takes the URLs configured
now, a one-off URL is reused as recorded, an import-folder file is resolved
again by its name, and a Check is repeated on the same digest. **A release
item is retried from its recorded address** ("recorded"), never through the
settings in effect: an address either slot changed since the first Get does
not move it, and the answer names the address (P2-3). **An item an
older record holds as ``upload``** (a file sent from the browser before the
retirement) is read as before and never retried, never skipped unsaid: its
words say that the browser upload no longer exists and to add the file from
the import folder (`UPLOAD_RETIRED`).

Module: src/api/services/source_acquisition.py
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from src.api.services import server_lists
from src.api.services.training_manager import (
    refusal_logged,
    start_from_one_reading,
    training_manager,
)
from src.config import server_settings, system_refusals
from src.config.deployment_settings import KEY_SOURCES_DIR
from src.config.kg_sources import SOURCE_ROLES, check_source_url

__all__ = ["AcquisitionRefused", "CHOICES", "JOB_KIND", "RequestItem", "UPLOAD_RETIRED", "retry",
           "start"]

#: The runner's job type for a source batch (its `JOB_TYPES` row).
JOB_KIND = "sources"
#: How a role's file is chosen (module docstring).
CHOICES: Tuple[str, ...] = ("configured", "url", "server_file", "adopted", "release")
#: **The way forward for an item an older record holds as a file sent from the browser**
#: (choice ``upload``, retired 2026-12-02 by the owner's rule of 2026-12-01), instead of Retry.
#: Until then: "Send the file again".
UPLOAD_RETIRED = "The browser upload no longer exists. Add the file from the import folder."
#: The statuses of a job that has not ended.
_NOT_ENDED = ("starting", "running", "stopping")
#: Where the job's staging is, inside the source files folder.
_INCOMING = ".incoming"


class AcquisitionRefused(ValueError):
    """A batch that cannot be started, in words for the operator; nothing was
    started and nothing moved."""


@dataclass(frozen=True)
class RequestItem:
    """One role of a Get: its `method` (one of `CHOICES`) and what that choice
    needs: `url` for ``url``, `intake_name` for ``server_file``, `sha256` for
    ``adopted`` (Check); for ``release``, the `release` and, when given, its
    address (`url`), and the job a retry repeats (`retry_of`, whose recorded
    address `url` then is; K01 commit 4)."""

    role: str
    method: str
    url: Optional[str] = None
    intake_name: Optional[str] = None
    sha256: Optional[str] = None
    release: str | None = None
    retry_of: str | None = None


class _Plan(NamedTuple):
    """A batch resolved once: the child's arguments, the record's inputs (plain
    data) and the job's staging."""

    args: List[str]
    inputs: Dict[str, Any]
    staging: Path


def _sources_root(environ: Optional[Mapping[str, str]], job_id: str | None = None,
                  roles: Sequence[str] = ()) -> Path:
    """The source files folder in effect, **kept apart as Settings keeps it** (the
    write rule, 2026-12-16): its reader compares it with the older folders in
    effect; this also compares it with a newer one set and not in effect (a
    transfer folder set at its path), before the job's staging is made in it.
    *(Fix round 2, F9:)* the places the job writes are compared with it, in this
    one reading: its staging, made here, and each role's folder, where its child
    keeps the file (a data job the runner started is not checked again), so a
    folder mounted whole at ``.incoming`` or at ``<root>/hpo`` is seen."""
    setting = server_settings.sources_directory(environ)
    if not setting.available:
        raise AcquisitionRefused(setting.problem)
    root = Path(setting.value)
    writes = [(KEY_SOURCES_DIR, root / role, f"The {role} files' folder") for role in roles]
    if job_id is not None:
        writes.insert(0, (KEY_SOURCES_DIR, root / _INCOMING / job_id, "The source files' staging"))
    try:
        server_settings.command_folders_apart({KEY_SOURCES_DIR: setting.value}, flags={},
                                              environ=environ, writes=writes)
    except server_settings.DirectoryRefused as exc:
        said = str(exc)
        raise AcquisitionRefused(f"{said[:1].upper()}{said[1:]} Nothing was started.") from None
    return setting.value


def _checked(role: str, urls: Sequence[str], where: str) -> Tuple[str, ...]:
    try:
        return tuple(check_source_url(url) for url in urls)
    except ValueError as exc:
        raise AcquisitionRefused(f"The {where} URL for {role} is refused: {exc}.") from None


def _unreceipted(root: Path, role: str, sha256: Any) -> Path:
    """The stored `role` file named `sha256` that Check may adopt: there, one
    file, and with no receipt saying it was checked. `role`'s folder the system
    refused to list or check (the store's entry of that role with no digest) is
    refused with its words (N3 fix round 1, F2, 2026-12-20)."""
    from src.kg import source_store

    for entry in source_store.list_store(root):
        if entry.role == role and (entry.sha256 == sha256 or not entry.sha256):
            if entry.path is None or entry.size_bytes is None:
                raise AcquisitionRefused(entry.problem or f"No {role} file {str(sha256)[:12]} is kept.")
            if entry.buildable:
                raise AcquisitionRefused(f"The {role} file {sha256[:12]} is already checked; "
                                         "there is nothing to adopt.")
            return entry.path
    raise AcquisitionRefused(f"No {role} file {str(sha256)[:12]} is kept in {root}.")


def _plan(items: Sequence[RequestItem], *, job_id: str,
          environ: Optional[Mapping[str, str]] = None) -> _Plan:
    """Resolve a batch once (the module docstring's snapshot), without starting
    or moving anything.

    Raises:
        AcquisitionRefused: no source files folder, an empty batch, a role
            listed twice or unknown, a choice that is not one (``upload``, the
            retired browser upload, among them), a URL the rule refuses, an
            import-folder file not offered, a Check of a file that has nothing
            to adopt, or settings that cannot be read.
    """
    if not items:
        raise AcquisitionRefused("No file is chosen; nothing was started.")
    roles = [item.role for item in items]
    for role in roles:
        if role not in SOURCE_ROLES:
            raise AcquisitionRefused(f"{str(role)[:40]!r} is not a source role "
                                     f"({', '.join(SOURCE_ROLES)}).")
    if len(set(roles)) != len(roles):
        raise AcquisitionRefused("A role is chosen twice; a Get takes one file per role.")
    for item in items:
        if item.method not in CHOICES:
            raise AcquisitionRefused(f"{str(item.method)[:40]!r} is not a way to get a file "
                                     f"({', '.join(CHOICES)}).")
    root = _sources_root(environ, job_id, roles)
    staging = root / _INCOMING / job_id

    settings = None
    if any(item.method in ("configured", "url", "release") for item in items):
        from src.ontology.settings import OntologySettingsError, load_ontology_settings

        try:
            settings = load_ontology_settings()
        except OntologySettingsError as exc:
            raise AcquisitionRefused(f"The source settings cannot be read: {exc}.") from None
    allowed = tuple(settings.allowed_hosts) if settings is not None else ()

    args: List[str] = ["--sources-dir", str(root)]
    for host in allowed:
        args += ["--allowed-host", host]
    sources: List[str] = []
    recorded: List[Dict[str, Any]] = []
    for item in sorted(items, key=lambda i: SOURCE_ROLES.index(i.role)):
        role = item.role
        if item.method == "release":
            url, address, release = _release_item(item, settings)
            sources.append(f"{role}={url}")
            args += ["--release", f"{role}={release}"]
            recorded.append({"role": role, "choice": "release", "release": release, "urls": [url],
                             "address": address, "retry_of": item.retry_of})
        elif item.method == "configured":
            urls = _checked(role, settings.urls_for(role), "configured")
            if not urls:
                raise AcquisitionRefused(f"No URL is configured for {role}.")
            sources += [f"{role}={url}" for url in urls]
            recorded.append({"role": role, "choice": "configured", "urls": list(urls),
                             "layer": settings.url_layers.get(role)})
        elif item.method == "url":
            urls = _checked(role, [item.url or ""], "given")
            sources.append(f"{role}={urls[0]}")
            recorded.append({"role": role, "choice": "url", "urls": list(urls)})
        elif item.method == "server_file":
            try:
                path = server_lists.resolve_intake_file(item.intake_name, environ=environ, kind=role)
            except server_lists.ServerListRefused as exc:
                raise AcquisitionRefused(f"{exc}.") from None
            sources.append(f"{role}={path}")
            recorded.append({"role": role, "choice": "server_file",
                             "intake_name": path.name})
        else:  # adopted
            path = _unreceipted(root, role, item.sha256)
            sources.append(f"{role}={path}")
            recorded.append({"role": role, "choice": "adopted", "sha256": item.sha256})
    inputs = {"sources_dir": str(root), "allowed_hosts": list(allowed), "items": recorded}
    return _Plan(args + sources, inputs, staging)


def _release_item(item: RequestItem, settings: Any) -> tuple[str, str, str]:
    """A ``release`` item's one address, how it was chosen (``given``,
    ``configured`` or ``recorded``) and its release (K01 commit 4; the module
    docstring). The release is checked as ``YYYY-MM-DD`` first, before it names
    anything; the address then passes the URL rule as every URL does.

    Raises:
        AcquisitionRefused: a release that is not ``YYYY-MM-DD``; a retry whose
            record holds no address; a configured source the release table does
            not know.
    """
    from src.config.kg_sources import RELEASE_TEXT
    from src.kg.acquire import ROLE_WORDS
    from src.ontology.settings import release_address

    role, release = item.role, item.release
    if not isinstance(release, str) or not RELEASE_TEXT.fullmatch(release):
        raise AcquisitionRefused(f"{str(release)[:40]!r} is not a release: a release is written "
                                 "YYYY-MM-DD. Nothing was started.")
    if item.retry_of is not None:
        if not item.url:
            raise AcquisitionRefused(f"Job {item.retry_of} recorded no address for the {role} "
                                     f"release {release}, so it is not retried. Get release "
                                     f"{release} again. Nothing was started.")
        return _checked(role, [item.url], "recorded")[0], "recorded", release
    if item.url:
        return _checked(role, [item.url], "given")[0], "given", release
    configured = settings.urls_for(role)
    url = release_address(role, configured[0], release) if configured else None
    if url is None:
        words = ROLE_WORDS[role]
        raise AcquisitionRefused(f"The configured {words[:1].upper()}{words[1:]} source names no "
                                 "release address. Give the release's address.")
    return _checked(role, [url], "release")[0], "configured", release


def _refused(error: str) -> Dict[str, Any]:
    return {"success": False, "job_id": None, "status": "idle", "error": error}


def start(items: Sequence[RequestItem]) -> Dict[str, Any]:
    """**Get**: start one data job for the batch `items`. Resolves the
    snapshot once (`_plan`), from one reading of the settings, again from a
    new one when an Apply lands meanwhile (`start_from_one_reading`), makes
    the job's own staging, and starts the job
    (`TrainingManager.start_data_job`), which owns that staging from then on.
    Returns the runner's ``{"success", "job_id", "status", "error"}``."""
    return start_from_one_reading(lambda: _start(items))


def _start(items: Sequence[RequestItem]) -> Dict[str, Any]:
    """`start` from the one reading it holds."""
    job_id = training_manager.new_job_id(JOB_KIND)
    try:
        plan = _plan(items, job_id=job_id)
    except AcquisitionRefused as exc:
        return _refused(str(exc))
    try:
        plan.staging.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise
    except OSError as exc:
        # A store folder the account cannot write, a full disk (integration condition 5,
        # R14, 2026-12-21): its class and step, N3's one classification, logged once here;
        # the OSError left the start, and the page said only the guard's unexpected error.
        said, step = refusal_logged(exc, system_refusals.CREATE,
                                    f"The staging {plan.staging} of job {job_id} could not be made")
        return _refused(f"The source files' staging could not be made ({said}). {step} "
                        "Nothing was started.")
    try:
        result = training_manager.start_data_job(
            JOB_KIND, job_id=job_id, args=plan.args, inputs=plan.inputs,
            owned_paths=[plan.staging],
            folders={KEY_SOURCES_DIR: Path(plan.inputs["sources_dir"])})
    except BaseException:
        shutil.rmtree(plan.staging, ignore_errors=True)
        raise
    if not result.get("success"):
        # A job that did not start owns nothing (the runner may have removed its staging
        # already).
        shutil.rmtree(plan.staging, ignore_errors=True)
    return result


def _kept(reached: Any) -> bool:
    """Whether a progress item says its file was kept: it reached
    ``buildable`` and carries no reason. **The level is how far the file got,
    not whether it was kept** (review SRC-R2, 2026-11-29): a file checked as
    buildable that then could not be kept (a full disk, a folder made
    read-only, another file already kept under its digest's name) keeps that
    level with why it was not kept, as every failure keeps its level and its
    reason (`src.kg.acquire`). A kept file's item is written after its
    publish, with no reason."""
    return (isinstance(reached, Mapping) and reached.get("level") == "buildable"
            and not reached.get("reason"))


def _failed_items(status: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """The items of an ended job that were not kept (`_kept`): one refused at
    any level, one checked but not kept, and one a cancel stopped before it
    began."""
    progress = status.get("progress") or {}
    reached = progress.get("items") if isinstance(progress, Mapping) else None
    reached = reached if isinstance(reached, Mapping) else {}
    items = (status.get("inputs") or {}).get("items") or []
    return [item for item in items if isinstance(item, Mapping)
            and not _kept(reached.get(item.get("role")))]


def retry(job_id: str) -> Dict[str, Any]:
    """**Retry**: a new job, with a new id, for the failed items of the ended
    sources job `job_id`, from its record's choices (module docstring). An item
    an older record holds as a file sent from the browser (``upload``) is not
    retried; the answer's ``not_retried`` maps its role to `UPLOAD_RETIRED`.
    Refused, with the job's words: a job that is not known, not a sources job,
    still running, or with no failed item (or only such sent ones, said by
    role). A ``release`` item is retried from its recorded address (K01
    commit 4), and the answer's ``release_addresses`` maps its role to it."""
    status = training_manager.job_status(job_id)
    if status is None:
        return _refused(f"No job {str(job_id)[:80]} is known to this service; nothing was "
                        "started.")
    if status.get("kind") != JOB_KIND:
        return _refused(f"Job {job_id} is not a source download; nothing was started.")
    if status.get("status") in _NOT_ENDED:
        return _refused(f"{status.get('noun') or 'The source download'} (job {job_id}) is still "
                        "running; nothing was started.")
    failed = _failed_items(status)
    again: Dict[str, str] = {}
    addresses: dict[str, str] = {}
    items: List[RequestItem] = []
    for item in failed:
        role, choice = item.get("role"), item.get("choice")
        if choice == "upload":
            # An older record's file sent from the browser: read, never retried, and said
            # (the browser upload was retired on 2026-12-02).
            again[role] = UPLOAD_RETIRED
        elif choice == "configured":
            items.append(RequestItem(role, "configured"))
        elif choice == "url":
            urls = item.get("urls") or []
            items.append(RequestItem(role, "url", url=urls[0] if urls else None))
        elif choice == "server_file":
            items.append(RequestItem(role, "server_file", intake_name=item.get("intake_name")))
        elif choice == "adopted":
            items.append(RequestItem(role, "adopted", sha256=item.get("sha256")))
        elif choice == "release":
            # From the address the record holds, never the settings in effect (K01 commit 4).
            urls = item.get("urls") or []
            url = urls[0] if urls and isinstance(urls[0], str) else None
            items.append(RequestItem(role, "release", url=url, release=item.get("release"),
                                     retry_of=job_id))
            if url is not None:
                addresses[role] = url
    if not items:
        if again:
            roles = ", ".join(sorted(again))
            return {**_refused(f"The file for {roles} was sent from a browser to job {job_id}, "
                               f"so it is not retried. {UPLOAD_RETIRED} Nothing was started."),
                    "not_retried": again}
        return _refused(f"Job {job_id} has no failed item; nothing was started.")
    result = start(items)
    if addresses:
        # Where each release item is fetched from again: the address its record holds (P2-3).
        result = {**result, "release_addresses": addresses}
    return {**result, "not_retried": again} if again else result
