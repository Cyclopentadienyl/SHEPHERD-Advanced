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
batch), the deployment's allowed hosts, an import-folder file's path and a
sent file's place are resolved when the job is started and passed in its
command line; the child never reads settings. So saving another URL while a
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
- ``upload``: a file sent from the browser, by its upload id, **claimed**
  from the receiver (`src.api.services.uploads.claim_upload`: a discard while
  the job starts, the page replacing it, leaves it to the job; BACKLOG 79 (b),
  2026-12-01); it is put into the job's own staging,
  ``<sources_dir>/.incoming/<job_id>/``, before the job starts, and leaves its
  own name only once the job has started (`start`, `uploads.release_upload`);
  it then leaves with the job, kept or not, and a start that fails leaves it
  where it was sent (or removes it, if the page let it go meanwhile);
- ``adopted``: **Check**, a stored file with no receipt, by its digest: the
  job re-verifies it and adds a receipt of unknown origin.

The job's record keeps each item's choice beside the snapshot taken from it
(`inputs`), as plain data. **Retry** is a new job, with a new id, for the
failed items of an ended job: a configured item takes the URLs configured
now, a one-off URL is reused as recorded, an import-folder file is resolved
again by its name, a Check is repeated on the same digest, and a sent file is
not retried (its bytes left with its job): "Send the file again".

Module: src/api/services/source_acquisition.py
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from src.api.services import server_lists, uploads
from src.api.services.training_manager import start_from_one_reading, training_manager
from src.config import server_settings
from src.config.kg_sources import SOURCE_ROLES, check_source_url

__all__ = ["AcquisitionRefused", "CHOICES", "JOB_KIND", "RequestItem", "SEND_AGAIN", "retry",
           "start"]

#: The runner's job type for a source batch (its `JOB_TYPES` row).
JOB_KIND = "sources"
#: How a role's file is chosen (module docstring).
CHOICES: Tuple[str, ...] = ("configured", "url", "server_file", "upload", "adopted")
#: What a sent file that was not kept asks for, instead of Retry.
SEND_AGAIN = "Send the file again"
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
    needs: `url` for ``url``, `intake_name` for ``server_file``, `upload_id`
    for ``upload``, `sha256` for ``adopted`` (Check)."""

    role: str
    method: str
    url: Optional[str] = None
    intake_name: Optional[str] = None
    upload_id: Optional[str] = None
    sha256: Optional[str] = None


class _Plan(NamedTuple):
    """A batch resolved once: the child's arguments, the record's inputs (plain
    data), the job's staging, and the sent files to put into it (each its
    upload id, claimed from the receiver, its file, and its place in the
    staging)."""

    args: List[str]
    inputs: Dict[str, Any]
    staging: Path
    sent: List[Tuple[str, Path, Path]]


def _sources_root(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.sources_directory(environ)
    if not setting.available:
        raise AcquisitionRefused(setting.problem)
    return setting.value


def _checked(role: str, urls: Sequence[str], where: str) -> Tuple[str, ...]:
    try:
        return tuple(check_source_url(url) for url in urls)
    except ValueError as exc:
        raise AcquisitionRefused(f"The {where} URL for {role} is refused: {exc}.") from None


def _unreceipted(root: Path, role: str, sha256: Any) -> Path:
    """The stored `role` file named `sha256` that Check may adopt: there, one
    file, and with no receipt saying it was checked."""
    from src.kg import source_store

    for entry in source_store.list_store(root):
        if entry.role == role and entry.sha256 == sha256:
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
    or moving anything; each sent file claimed from the receiver
    (`uploads.claim_upload`), for the start to release (`start`). A refused
    batch releases what it claimed.

    Raises:
        AcquisitionRefused: no source files folder, an empty batch, a role
            listed twice or unknown, a choice that is not one, a URL the rule
            refuses, an import-folder file not offered, a sent file that is
            gone, was sent into another folder, was replaced or removed on the
            page after Get read its choices (`uploads.claim_upload`'s own
            words), or is being taken by another Get, a Check of a file that
            has nothing to adopt, or settings that cannot be read.
    """
    claimed: List[str] = []
    try:
        return _planned(items, job_id=job_id, environ=environ, claimed=claimed)
    except BaseException:
        _release(claimed, taken=False)
        raise


def _release(claimed: Sequence[str], *, taken: bool) -> None:
    """Every sent file `claimed` released to the receiver (`uploads.release_upload`)."""
    for upload_id in claimed:
        uploads.release_upload(upload_id, taken=taken)


def _planned(items: Sequence[RequestItem], *, job_id: str,
             environ: Optional[Mapping[str, str]], claimed: List[str]) -> _Plan:
    """`_plan`'s work; each sent file it claims is added to `claimed`."""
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
    root = _sources_root(environ)
    staging = root / _INCOMING / job_id

    settings = None
    if any(item.method in ("configured", "url") for item in items):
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
    sent: List[Tuple[str, Path, Path]] = []
    for item in sorted(items, key=lambda i: SOURCE_ROLES.index(i.role)):
        role = item.role
        if item.method == "configured":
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
        elif item.method == "upload":
            # The sent file's receiver (the browser intake lane, INTERFACE_SPEC
            # §2.3): it refuses a file sent into a folder that is no longer the
            # source files folder, and holds the file for this start (a claim)
            # until `start` releases it.
            try:
                staged = uploads.claim_upload(role, item.upload_id, environ)
            except uploads.UploadRefused as exc:
                raise AcquisitionRefused(exc.words) from None
            claimed.append(staged.upload_id)
            destination = staging / f"{role}.sent"
            sent.append((staged.upload_id, Path(staged.path), destination))
            sources.append(f"{role}={destination}")
            args += ["--name", f"{role}={staged.name}"]
            recorded.append({"role": role, "choice": "upload", "upload_id": staged.upload_id,
                             "name": staged.name, "sha256": staged.sha256})
        else:  # adopted
            path = _unreceipted(root, role, item.sha256)
            sources.append(f"{role}={path}")
            recorded.append({"role": role, "choice": "adopted", "sha256": item.sha256})
    inputs = {"sources_dir": str(root), "allowed_hosts": list(allowed), "items": recorded}
    return _Plan(args + sources, inputs, staging, sent)


def _refused(error: str) -> Dict[str, Any]:
    return {"success": False, "job_id": None, "status": "idle", "error": error}


def start(items: Sequence[RequestItem]) -> Dict[str, Any]:
    """**Get**: start one data job for the batch `items`. Resolves the
    snapshot once (`_plan`), from one reading of the settings, again from a
    new one when an Apply lands meanwhile (`start_from_one_reading`), puts
    each sent file into the job's own staging (`_give_to_job`), and starts the
    job (`TrainingManager.start_data_job`), which owns that staging from then
    on. Returns the runner's ``{"success", "job_id", "status", "error"}``.

    **A sent file leaves its own name only once the job has started**
    (review SRC-R6, 2026-11-29). Until then it is in the staging under a
    second name, so a start that is refused, or whose process cannot be
    started (the runner then removes the job's staging with what is in it),
    starts nothing and leaves every sent file where it was sent, for the next
    Get. It used to be moved into the staging first, and was removed with it.
    **The start holds each sent file it took** (`uploads.claim_upload`, until
    `uploads.release_upload` here; BACKLOG 79 (b), 2026-12-01), so a discard
    while it starts (the page replacing the role's file with one sent
    meanwhile) leaves the file to the job."""
    return start_from_one_reading(lambda: _start(items))


def _start(items: Sequence[RequestItem]) -> Dict[str, Any]:
    """`start` from the one reading it holds."""
    job_id = training_manager.new_job_id(JOB_KIND)
    try:
        plan = _plan(items, job_id=job_id)
    except AcquisitionRefused as exc:
        return _refused(str(exc))
    started = False
    try:
        plan.staging.mkdir(parents=True, exist_ok=False)
        try:
            for _, source, destination in plan.sent:
                try:
                    _give_to_job(source, destination)
                except OSError as exc:
                    shutil.rmtree(plan.staging, ignore_errors=True)
                    return _refused(
                        f"The file sent for {destination.stem} could not be put in the job's "
                        f"staging ({exc.strerror or type(exc).__name__}); nothing was started, "
                        "and the file stays where it was sent.")
            result = training_manager.start_data_job(
                JOB_KIND, job_id=job_id, args=plan.args, inputs=plan.inputs,
                owned_paths=[plan.staging])
        except BaseException:
            shutil.rmtree(plan.staging, ignore_errors=True)
            raise
        if not result.get("success"):
            # A job that did not start owns nothing (the runner may have removed
            # its staging already); each sent file still has its own name.
            shutil.rmtree(plan.staging, ignore_errors=True)
            return result
        started = True
        return result
    finally:
        # Started, the job has its own name of each sent file, and the
        # receiver removes this one; not, each stays held for the page.
        _release([upload_id for upload_id, _, _ in plan.sent], taken=started)


def _give_to_job(sent: Path, destination: Path) -> None:
    """The sent file at `destination`, in the job's staging, **under a second
    name**, keeping its own until the job has started (`start`): a hard link
    (the same file, nothing copied), or a copy where the folder's filesystem
    has no hard links.

    Raises:
        OSError: neither could be made (the file is gone, the disk is full).
    """
    try:
        os.link(sent, destination)
    except OSError:
        shutil.copy2(sent, destination)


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
    sources job `job_id`, from its record's choices (module docstring). A sent
    file is not retried; the answer's ``not_retried`` maps its role to
    `SEND_AGAIN`. Refused, with the job's words: a job that is not known, not
    a sources job, still running, or with no failed item (or only sent ones)."""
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
    items: List[RequestItem] = []
    for item in failed:
        role, choice = item.get("role"), item.get("choice")
        if choice == "upload":
            again[role] = SEND_AGAIN
        elif choice == "configured":
            items.append(RequestItem(role, "configured"))
        elif choice == "url":
            urls = item.get("urls") or []
            items.append(RequestItem(role, "url", url=urls[0] if urls else None))
        elif choice == "server_file":
            items.append(RequestItem(role, "server_file", intake_name=item.get("intake_name")))
        elif choice == "adopted":
            items.append(RequestItem(role, "adopted", sha256=item.get("sha256")))
    if not items:
        if again:
            roles = ", ".join(sorted(again))
            return {**_refused(f"The file for {roles} was sent from this computer and left "
                               f"with job {job_id}: {SEND_AGAIN}."), "not_retried": again}
        return _refused(f"Job {job_id} has no failed item; nothing was started.")
    result = start(items)
    return {**result, "not_retried": again} if again else result
