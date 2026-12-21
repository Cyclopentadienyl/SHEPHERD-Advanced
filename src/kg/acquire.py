"""
Getting source files into the store: one batch, each file checked as its role
=============================================================================
The Datasets round (T02; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.5, §2.6). One acquisition takes a batch of roles, each from a download (a
list of URLs tried in order), a file in the import folder, or a stored file
with no receipt (Check), and for each one (a file sent from the browser, its
own way in until the owner's rule of 2026-12-01 retired the browser upload,
is refused as no way to acquire a file since 2026-12-02):

1. **receives** it whole into the job's own staging,
   ``<sources_dir>/.incoming/<job_id>/``: a download through the one transfer
   (`src.ontology.loader.download_first` over
   `src.ontology.download.download_ontology`, with the role's size limit and
   the whole-transfer deadline), a local file copied and hashed as it is
   written (`src.utils.fingerprint.DigestingFile`; the user's file is never
   moved or linked). A local file is
   opened by `fingerprint.open_regular`, so a FIFO or a socket put where a
   file was named is refused at once instead of holding the data slot, and a
   file a package lists is opened inside its package and never through a
   link (*since the package round, 2026-12-01*); a file whose bytes are not
   the digest its item expects (`AcquireItem.expect_sha256`: a package's
   source file, by its record) is refused at ``received``;
2. **verifies** it (`verify_source`): its format, then the build's own reader
   (`OntologyLoader.load(path, expect=role)`, `HPOAnnotationParser.scan`), so
   "buildable" means what a build would do with it;
3. **publishes** it (`src.kg.source_store.publish`), only when buildable, with
   a receipt saying how it was acquired.

Items run one after another, in role order. A file that fails keeps the level
it reached and why ("Received 35.8 MB; this is an HTML page, not an annotation
file."), publishes nothing, and leaves an earlier stored file untouched; the
next item still runs. **A cancel publishes nothing more**: the runner's SIGINT
(`KeyboardInterrupt`) and an orphaned job's `JobOrphaned` are `BaseException`s
that stop the batch where it is, and the job's staging is removed on every
way out. A publish already under way finishes first (`interrupt_deferred`),
so a cancel never lands between a file and its receipt.

**What a progress report holds** (`progress`, the child's
`src.utils.job_progress.JobProgress`): the stage, the bytes received of a
declared total (no total, no made-up percentage), and per role the level
reached, its reason, digest and size. No URL or path is in it, so no
credential and no signed query can be. **An item was kept when it reached
``buildable`` with no reason**: a file checked as buildable that then could
not be kept (a full disk, a folder made read-only, another file already
under its digest's name) keeps that level, with why, like every failure
(`source_acquisition._kept`, which Retry reads).

**The URL list's rule is the build's**: a refused or failed address moves on
to the next, and a file that arrived whole and then fails its check is not
followed by the next address (`download_first`).

Module: src/kg/acquire.py
"""
from __future__ import annotations

import errno
import os
import shutil
import stat
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from src.config.deployment_settings import utc_stamp
from src.config.kg_sources import (ANNOTATION_ROLES, ONTOLOGY_ROLES, RELEASE_RULE, SOURCE_ROLES,
                                   release_of, strip_credentials)
from src.data_sources.hpo_annotations import AnnotationFormatError, HPOAnnotationParser
from src.kg import source_store
from src.kg.source_store import (
    INCOMING,
    MB,
    SIZE_LIMITS,
    Receipt,
    SourceRefused,
    StoredSource,
    canonical_name,
)
from src.utils.file_modes import create_staging_file, size_words
from src.utils.fingerprint import DigestingFile, NotRegularFile, ReadOutside, open_regular
from src.utils.interrupts import interrupt_deferred

__all__ = [
    "AcquireItem",
    "FREE_SPACE_MARGIN",
    "ItemResult",
    "NOT_RECEIVED",
    "ROLE_WORDS",
    "TRANSFER_DEADLINE_SECONDS",
    "Verified",
    "acquire",
    "verify_source",
]

#: The most one URL's whole transfer may take (INTERFACE_SPEC §4.2): 1 GB at
#: about 0.6 MB/s. It stops a slow-drip server holding the data slot.
TRANSFER_DEADLINE_SECONDS = 30 * 60
#: The free space kept beyond a file's size before it is received (§4.2).
FREE_SPACE_MARGIN = 512 * MB
#: The level a progress report gives a file of which nothing arrived whole.
NOT_RECEIVED = "none"
#: How words name each role (a package job's refusals say them too).
ROLE_WORDS = {"hpo": "HPO", "mondo": "MONDO", "phenotype_hpoa": "disease annotation",
               "genes_to_phenotype": "gene annotation"}
#: A download error's reason, in words without a host (`FetchAttempt.reason`).
_TRANSFER_WORDS = {
    # True whatever the deployment admits (A20, T08 2026-11-30: "only public
    # addresses are fetched" was said of a loopback fixture an administrator
    # may allow); naming no setting, as INTERFACE_SPEC §6 question 2 decides.
    "refused_by_policy": "the address or a redirect is refused: only public addresses and "
                         "hosts an administrator allowed are fetched",
    "host_unresolved": "its host name has no answer from this machine",
    "truncated": "it ended before all of its bytes arrived",
    "too_large": "it is larger than the size limit",
    "timed_out": "it did not arrive in time",
    "no_space": "the disk is too full to keep it",
    "transfer_failed": "the transfer failed",
}


@dataclass(frozen=True)
class AcquireItem:
    """One role of a batch: how its file is had. `method` is one of
    `source_store.METHODS` this job still takes: ``download`` takes `urls`
    (tried in order); the others take `path` (``server_file``: a file in the
    import folder, copied; ``adopted``: a stored file with no receipt,
    re-verified against its digest). ``upload``, a file sent from the browser,
    is a receipt's method still read (an older receipt) but no way to acquire a
    file since 2026-12-02. `locator` is what its receipt says it came from when
    that is not the URL (an import-folder name, a package's
    ``<package>/sources/<file>``, `source_store.package_locator`).

    *Since the package round (2026-12-01; `docs/working/packages/SPEC.md`
    C.3):* `expect_sha256` is the digest the received bytes must have, or the
    item is refused at ``received`` (a package's source file, whose record
    lists it), as an adoption is refused for bytes that are not its
    directory's digest; `within` bounds the open of a local file to a folder
    (resolved), and `follow_links` False refuses a link as its last part
    (`fingerprint.open_regular`). The import folder's own links an operator
    made are followed, as before (`follow_links` True, no `within`).

    *Since KG K01 commit 4 (BACKLOG 123, 2026-12-20; the K01-K03 design, D1.6):*
    `release` is the release a **release Get** asked for (``YYYY-MM-DD``), a
    download from one address: the file is kept only when it declares that
    release, or declares nothing at all (then its receipt says ``requested``);
    another declared release, or a declaration the rule cannot read, is refused
    at ``format_ok`` and nothing is kept (`_as_asked`)."""

    role: str
    method: str
    urls: Tuple[str, ...] = ()
    path: Optional[Path] = None
    locator: Optional[str] = None
    expect_sha256: Optional[str] = None
    within: Optional[Path] = None
    follow_links: bool = True
    release: str | None = None


@dataclass(frozen=True)
class Verified:
    """A file that reads as its role (`verify_source`): its form and store
    name, the SHA-256 and size of the bytes the check read, the version the
    file declares, and what the check counted (``terms``; ``rows`` and
    ``rows_with_hp_id``). **Its release and how it is known** (KG K01, BACKLOG
    123, 2026-12-20; the K01-K03 design, D1.5): `release` and `release_basis`
    by `src.config.kg_sources.RELEASE_RULE` on what the bytes checked declare
    (``declared``, ``unreadable`` or ``none``)."""

    role: str
    form: str
    filename: str
    sha256: str
    size_bytes: int
    declared_version: Optional[str]
    counts: Mapping[str, int] = field(default_factory=dict)
    level: str = "buildable"
    release: str | None = None
    release_basis: str = "none"
    #: What the rule read: the ``data-version``, or phenotype.hpoa's ``#hpo-version:``
    #: (its declared version when it has none), for a refusal's words.
    release_from: str | None = None


@dataclass(frozen=True)
class ItemResult:
    """What one item came to: `kept` (published, `stored` its store entry), or
    the level it reached (`level`, `NOT_RECEIVED` when nothing arrived whole),
    why it was not kept (`reason`, the fact only) and, where the store named
    it, what is in the way (`cause`, `SourceRefused.cause`), for a page that
    chooses its way forward by it (review fix R12S-4, 2026-12-01)."""

    role: str
    method: str
    kept: bool
    level: str
    reason: Optional[str] = None
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    stored: Optional[StoredSource] = None
    cause: Optional[str] = None


def _received(size: int, why: str) -> str:
    return f"Received {size_words(size)}; {why}."


def _ontology_form(head: bytes) -> Tuple[Optional[str], str]:
    """The ontology format the file's first bytes are (``"obo"``, ``"owl"``),
    or None and why not."""
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    lowered = text[:256].lower()
    if lowered.startswith((b"<!doctype html", b"<html", b"<head", b"<body")):
        return None, "this is an HTML page, not an ontology file"
    if lowered.startswith((b"<?xml", b"<rdf:rdf")):
        return "owl", ""
    for line in text.decode("utf-8", errors="replace").splitlines()[:50]:
        if line.startswith("format-version:"):
            return "obo", ""
    return None, "this is neither an OBO nor an OWL file"


def verify_source(role: str, path: Path) -> Verified:
    """Check that the file at `path` reads as `role`, level by level
    (`source_store.LEVELS`):

    - **received**: it is a regular file, not empty and within the role's size
      limit (`SIZE_LIMITS`); the transfer or the copy has already checked that
      every byte arrived;
    - **format_ok**: an ontology is OBO (``format-version:``) or OWL/RDF
      (``<?xml``, ``<rdf:RDF``), never an HTML page; an annotation file is not
      markup, is UTF-8 text and does not have the other annotation role's
      header (`HPOAnnotationParser.scan`);
    - **buildable**: the build's own reader reads it as `role`:
      `OntologyLoader().load(path, expect=role)` (the parse, the role check
      and the refusal of imports) or `HPOAnnotationParser().scan(role, path)`
      (at least one annotation row; no MONDO needed).

    The digest is the reader's own, of the bytes it parsed.

    Raises:
        SourceRefused: with the level reached and why it stopped there.
        ValueError: `role` is not a source role.
    """
    if role not in SOURCE_ROLES:
        raise ValueError(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    path = Path(path)
    try:
        info = path.lstat()
    except OSError as exc:
        raise SourceRefused(f"The file cannot be read ({exc.strerror or exc}).") from None
    if not stat.S_ISREG(info.st_mode):
        raise SourceRefused("This is not a regular file.")
    size = info.st_size
    if size == 0:
        raise SourceRefused("The file is empty.")
    limit = SIZE_LIMITS[role]
    if size > limit:
        raise SourceRefused(f"The file is {size_words(size)}, more than the "
                            f"{size_words(limit)} a {ROLE_WORDS[role]} file may be.")

    if role in ANNOTATION_ROLES:
        parser = HPOAnnotationParser()
        try:
            scan = parser.scan(role, path)
        except AnnotationFormatError as exc:
            reached = "received" if exc.level == "format_ok" else "format_ok"
            raise SourceRefused(_received(size, exc.why), level_reached=reached) from None
        read = parser.last_reads[role]
        # What the file declares as written, so a version the parser does not take still
        # declares one (K01 fix round 1, K01-P1-2, 2026-12-20).
        release, basis = release_of(role, scan.version_as_written, hpo_version=scan.hpo_version)
        return Verified(role=role, form=next(iter(source_store.CANONICAL_NAMES[role])),
                        filename=canonical_name(role), sha256=read.sha256,
                        size_bytes=read.size_bytes, declared_version=scan.declared_version,
                        counts={"rows": scan.rows, "rows_with_hp_id": scan.rows_with_hp_id},
                        release=release, release_basis=basis,
                        release_from=scan.hpo_version if scan.hpo_version is not None
                        else scan.version_as_written)

    with path.open("rb") as handle:
        head = handle.read(4096)
    form, why = _ontology_form(head)
    if form is None:
        raise SourceRefused(_received(size, why), level_reached="received")
    from src.ontology.loader import OntologyImportError, OntologyLoader
    from src.ontology.roles import OntologyRoleError

    try:
        # The build's own parse: the role check and the refusal of imports
        # run before it returns. Its cache is the staging the file is in, so
        # nothing is created elsewhere.
        ontology = OntologyLoader(cache_dir=path.parent).load(path, expect=role)
    except OntologyRoleError as exc:
        first = str(exc).replace(str(path), "the file").split(". ", 1)[0].rstrip(".")
        raise SourceRefused(_received(size, f"it is not the {ROLE_WORDS[role]} ontology: {first}"),
                            level_reached="format_ok") from None
    except OntologyImportError:
        raise SourceRefused(_received(size, "it declares imports, and a source file must be "
                                            "self-contained"),
                            level_reached="format_ok") from None
    except Exception as exc:  # noqa: BLE001 - pronto's parse errors have no one type
        raise SourceRefused(_received(size, f"it cannot be read as {form.upper()} "
                                            f"({type(exc).__name__})"),
                            level_reached="format_ok") from None
    digest = ontology.source_digest
    if not digest:  # pragma: no cover - the loader always takes one
        raise SourceRefused(_received(size, "its parse recorded no digest"),
                            level_reached="format_ok")
    release, basis = release_of(role, ontology.declared_version)
    return Verified(role=role, form=form, filename=canonical_name(role, form), sha256=digest,
                    size_bytes=size, declared_version=ontology.declared_version,
                    counts={"terms": ontology.num_terms}, release=release, release_basis=basis,
                    release_from=ontology.declared_version)


def _fetch_words(attempts: Sequence[Any]) -> str:
    """Why no URL delivered, from each attempt's reason: no host, no URL."""
    def words(attempt: Any) -> str:
        if attempt.reason == "http_status" and attempt.status is not None:
            return f"the address answered HTTP {attempt.status}"
        return _TRANSFER_WORDS.get(attempt.reason or attempt.outcome, _TRANSFER_WORDS["transfer_failed"])

    if len(attempts) == 1:
        return f"Nothing was received: {words(attempts[0])}."
    listed = "; ".join(f"{a.index} ({a.format.upper()}) {words(a)}" for a in attempts)
    return f"Nothing was received from the {len(attempts)} addresses: {listed}."


def _require_space(directory: Path, size: int) -> None:
    free = shutil.disk_usage(directory).free
    if free < size + FREE_SPACE_MARGIN:
        raise SourceRefused(f"Not received: the file is {size_words(size)} and "
                            f"{size_words(free)} is free; {size_words(FREE_SPACE_MARGIN)} more "
                            "than the file is kept free.")


#: What receiving an item gives: the staged path, the SHA-256 of the bytes
#: written (None where the transfer gave none), the size, the redirect hops and
#: the receipt's locator.
_Obtained = Tuple[Path, Optional[str], int, Tuple[str, ...], Optional[str]]


def _download(item: AcquireItem, staging: Path, policy: Any,
              progress: Optional[Any]) -> _Obtained:
    from src.ontology.download import OntologyDownloadError
    from src.ontology.loader import OntologyFetchError, download_first

    role = item.role

    def target_for(url: str) -> Path:
        if role in ONTOLOGY_ROLES:
            form = "owl" if url.split("?", 1)[0].lower().endswith(".owl") else "obo"
            return staging / canonical_name(role, form)
        return staging / canonical_name(role)

    def hook(received: int, declared: Optional[int]) -> None:
        if received == 0 and declared is not None:
            free = shutil.disk_usage(staging).free
            if free < declared + FREE_SPACE_MARGIN:
                raise OntologyDownloadError(
                    f"{declared:,} bytes are declared and {free:,} are free", reason="no_space")
        if progress is not None:
            progress.advance(received, declared)

    try:
        delivered = download_first(role, item.urls, target_for, policy=policy,
                                   max_bytes=SIZE_LIMITS[role],
                                   deadline_seconds=TRANSFER_DEADLINE_SECONDS, progress=hook)
    except OntologyFetchError as exc:
        said = _fetch_words(exc.attempts) if exc.attempts else str(exc)
        step = _status_step(item.release, exc.attempts or ()) if item.release is not None else None
        if step is not None:
            # A release Get's one address answered an HTTP error: its step (K01 fix round 3,
            # K01-P1-6, 2026-12-21: 404 and 410; fix round 4, 2026-12-21: every status), held
            # apart too (`steps`), so a page knows the reason ends with it (K01 part 2, fix
            # round 1, F4, 2026-12-21).
            raise SourceRefused(f"{said} {step}", steps=(step,)) from None
        raise SourceRefused(said) from None
    result = delivered.result
    url = item.urls[delivered.attempts[-1].index - 1]
    return (delivered.staged, result.sha256, int(result.size_bytes or 0), tuple(result.hops),
            strip_credentials(url))


def _copy_in(item: AcquireItem, staging: Path, progress: Optional[Any]) -> _Obtained:
    """A local file copied into the staging, read once and hashed as it is
    written. The user's file is never moved or linked.

    **Opened by `fingerprint.open_regular`** (the package round,
    2026-12-01): without blocking, so a FIFO put where a file was named is
    refused at once and never holds the data slot; a regular file only;
    inside `item.within` when given; and, unless `item.follow_links`, never
    through a link as its last part."""
    role, source = item.role, Path(item.path)
    limit = SIZE_LIMITS[role]
    try:
        reader = open_regular(source, within=item.within, follow_links=item.follow_links)
    except NotRegularFile:
        raise SourceRefused("Not received: this is not a regular file.") from None
    except ReadOutside:
        raise SourceRefused("Not received: the file lies outside the folder it was named "
                            "in.") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SourceRefused("Not received: the name is a link, and a link is not followed "
                                "here.") from None
        raise SourceRefused(f"Not received: the file cannot be opened ({exc.strerror or exc}).") from None
    with reader:
        info = os.fstat(reader.fileno())
        if info.st_size > limit:
            raise SourceRefused(f"Not received: the file is {size_words(info.st_size)}, more than "
                                f"the {size_words(limit)} a {ROLE_WORDS[role]} file may be.")
        _require_space(staging, info.st_size)
        handle, name = create_staging_file(staging / canonical_name(role, _form_of(role, source)),
                                           prefix=f".{role}.", suffix=".copy")
        staged = Path(name)
        try:
            with handle:
                sink = DigestingFile(handle)
                copied = 0
                while True:
                    chunk = reader.read(1 << 20)
                    if not chunk:
                        break
                    copied += len(chunk)
                    if copied > limit:
                        raise SourceRefused(f"Not received: the file grew past the "
                                            f"{size_words(limit)} limit while it was copied.")
                    sink.write(chunk)
                    if progress is not None:
                        progress.advance(copied, info.st_size)
                handle.flush()
                os.fsync(handle.fileno())
            if copied != info.st_size:
                raise SourceRefused("Not received: the file changed while it was copied.")
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    locator = None if item.method == "adopted" else (item.locator or source.name)
    return staged, sink.sha256, copied, (), locator


def _as_asked(item: AcquireItem, verified: Verified) -> tuple[str | None, str]:
    """**A release Get's comparison** (KG K01 commit 4, BACKLOG 123, 2026-12-20; the
    K01-K03 design, D1.6), after the file was checked: the release and basis its
    receipt records. With no release asked, the file's own (`Verified`). Asked, the
    file must declare that release (``declared``), or declare nothing at all
    (``requested``: the release asked, the weaker basis); another declared release,
    or a declaration the rule cannot read, is refused at ``format_ok``, and nothing
    is kept (a release Get never keeps another release, P2-4). *K01 fix round 3
    (K01-P1-6, 2026-12-21):* each refusal ends with its next step: the address of
    the release asked (`_release_step`), or, for a declaration the rule cannot
    read, a Get that names no release, which keeps it with its release not known.

    Raises:
        SourceRefused: the file is not the release asked, or does not say which.
    """
    asked = item.release
    if asked is None:
        return verified.release, verified.release_basis
    if verified.release_basis == "declared" and verified.release == asked:
        return verified.release, "declared"
    if verified.release_basis == "none":
        return asked, "requested"
    if verified.release_basis == "declared":
        made = "was made with HPO" if verified.role == "phenotype_hpoa" else \
            f"is {ROLE_WORDS[verified.role]}"
        why = f"it {made} release {verified.release}, not {asked}, so it is not kept"
        step = _release_step(asked)
    else:
        shown = "".join(ch for ch in str(verified.release_from or "") if ch.isprintable())[:80]
        why = (f"it declares {shown or 'a version'}, which is not read as a release here, so "
               f"it is not kept as release {asked}")
        # Kept as a latest Get keeps it, its release not known (P2-4); never guessed.
        step = "To keep it with no release, get it without naming one."
    raise SourceRefused(f"{_received(verified.size_bytes, why)} {step}", level_reached="format_ok",
                        steps=(step,))


def _release_step(asked: str) -> str:
    """**The next step of a release Get the address did not answer with that release**
    (K01 fix round 3, K01-P1-6, 2026-12-21): another release declared, or nothing there
    (HTTP 404, 410). The plan's own refusal of a configured source with no release
    address says the same ("Give the release's address.")."""
    return f"Give the address of release {asked}."


#: **A status the network on the way answers, not the address** (2026-12-21, K probe 2's N1):
#: 407, a proxy asking for its own sign-in, and 511, a network sign-in (a captive portal's).
#: Another address goes through the same proxy or network and gets the same.
_NETWORK_SIGN_IN_STATUSES = frozenset({407, 511})


def _status_step(asked: str, attempts: Sequence[Any]) -> str | None:
    """**The next step of a release Get whose one address answered an HTTP error**
    (K01 fix round 4, 2026-12-21; the adversarial probe of 1889f985, F2), by what the
    status says: nothing there (404, 410), the release's address (`_release_step`); the
    network on the way asking for a sign-in (407, 511, `_NETWORK_SIGN_IN_STATUSES`), the
    administrator's sign-in and the same Get (2026-12-21, K probe 2's N1: they had
    "Give another address", which reaches the same proxy or network, and 511 "again
    later"); the server's own failure or a wait it asks for (5xx, that is 500-599, 408,
    429), the same Get later; any other, the address refused this request, so another
    address of the release (a status of 600 or more among them, as both documents say:
    the test was ``status >= 500`` until 2026-12-21, K probe 2's N2). None for a failure
    that is not an HTTP status (a time-out, a refused host: a latest Get's words,
    unchanged). At 1889f985 only 404 and 410 named a step."""
    if len(attempts) != 1 or attempts[0].reason != "http_status" or attempts[0].status is None:
        return None
    status = attempts[0].status
    if status in (404, 410):
        return _release_step(asked)
    if status in _NETWORK_SIGN_IN_STATUSES:
        return (f"Network sign-in needed on the way: ask the administrator to sign this server "
                f"in to its proxy or network, then get release {asked} again.")
    if 500 <= status <= 599 or status in (408, 429):
        return f"Get release {asked} again later."
    return f"Give another address of release {asked}."


def _product(item: AcquireItem, locator: str | None) -> str | None:
    """**What the file was got as** (a receipt's ``product``; KG K01, BACKLOG 123,
    2026-12-20; the K01-K03 design, D1.5, P2-13): a download's, the last part of
    the address that delivered it as asked (`locator`, never a redirect hop), so
    ``hp.obo``, ``mondo-base.obo`` or ``phenotype.hpoa``; an import-folder,
    package or Check file's, its own name. The receipt's method says which of the
    two it is. None for an address whose path ends in no name."""
    if item.method == "download":
        if not locator:
            return None
        # As asked: the address passed the URL rule (no space or control character).
        return urllib.parse.urlsplit(locator).path.rsplit("/", 1)[-1] or None
    return Path(item.path).name if item.path is not None else None


def _form_of(role: str, path: Path) -> Optional[str]:
    """The form a local file's name suggests, for its staging name only; the
    check decides the form from the content."""
    if role in ONTOLOGY_ROLES:
        return "owl" if path.name.lower().endswith(".owl") else "obo"
    return None


def _acquire_one(root: Path, staging: Path, item: AcquireItem, *, job_id: str, policy: Any,
                 progress: Optional[Any]) -> ItemResult:
    role = item.role
    staged: Optional[Path] = None
    sha256: Optional[str] = None
    size: Optional[int] = None
    reached: Optional[str] = None
    try:
        if progress is not None:
            progress.stage("receiving", role=role, unit="bytes")
        # Made here, inside the item's own refusal: a folder that cannot be
        # written (made read-only, full) refuses each item with why, as at
        # the publish, never the batch (review P3-R5, 2026-12-01).
        staging.mkdir(parents=True, exist_ok=True)
        if item.method == "download":
            staged, sha256, size, hops, locator = _download(item, staging, policy, progress)
        elif item.method in ("server_file", "adopted"):
            staged, sha256, size, hops, locator = _copy_in(item, staging, progress)
        else:
            raise SourceRefused(f"{item.method!r} is not a way to acquire a file")
        if item.method == "adopted" and Path(item.path).parent.name != sha256:
            # Check adds a receipt to the file its directory names; bytes that
            # are not that digest are another file, and nothing is invented.
            raise SourceRefused(_received(size, "its bytes are not the digest its directory is "
                                          "named for, so it is not adopted"),
                                level_reached="received")
        if item.expect_sha256 is not None and sha256 != item.expect_sha256:
            # The same rule for a file named by its digest elsewhere (a
            # package's source file, by its record): other bytes are another
            # file, refused before any reader parses them.
            raise SourceRefused(_received(size, "its bytes are not the digest it was named by, "
                                          "so it is not kept"),
                                level_reached="received")
        reached = "received"
        if progress is not None:
            progress.item(role, "received", sha256=sha256, size_bytes=size)
            progress.stage("checking", role=role)
        verified = verify_source(role, staged)
        reached = verified.level
        if sha256 is not None and verified.sha256 != sha256:
            raise SourceRefused(_received(verified.size_bytes, "the file changed while it was "
                                          "checked, so what was checked is not what arrived"),
                                level_reached="received")
        sha256, size = verified.sha256, verified.size_bytes
        release, basis = _as_asked(item, verified)
        receipt = Receipt(role=role, sha256=sha256, size_bytes=size, filename=verified.filename,
                          declared_version=verified.declared_version, verification="buildable",
                          method=item.method, locator=locator, resolved=hops,
                          counts=dict(verified.counts), acquired_at=utc_stamp(), job_id=job_id,
                          release=release, release_basis=basis,
                          release_request=item.release, product=_product(item, locator),
                          release_rule=RELEASE_RULE)
        if progress is not None:
            # The service may have died since the check began: nothing is
            # published by an orphaned job (`JobOrphaned`).
            progress.check_parent()
        with interrupt_deferred():
            stored = source_store.publish(root, role, staged, receipt)
            if progress is not None:
                progress.item(role, "buildable", sha256=sha256, size_bytes=size)
        return ItemResult(role, item.method, True, "buildable", None, sha256, size, stored)
    except SourceRefused as exc:
        level = exc.level_reached or NOT_RECEIVED
        if progress is not None:
            # The steps its reason ends with, held apart (a release Get's own; K01 part 2, fix
            # round 1, F4, 2026-12-21): Sources adds its generic ways forward only without them.
            progress.item(role, level, reason=exc.reason, sha256=sha256, size_bytes=size,
                          cause=exc.cause, steps=exc.steps or None)
        return ItemResult(role, item.method, False, level, exc.reason, sha256, size,
                          cause=exc.cause)
    except OSError as exc:
        # The staging or the store could not be written (a full disk, a
        # folder made read-only): this item is not kept, the next one runs.
        reason = f"The file could not be kept ({exc.strerror or type(exc).__name__})."
        level = reached or NOT_RECEIVED
        if progress is not None:
            progress.item(role, level, reason=reason, sha256=sha256, size_bytes=size)
        return ItemResult(role, item.method, False, level, reason, sha256, size)
    finally:
        if staged is not None and staged.parent == staging:
            staged.unlink(missing_ok=True)


def acquire(root: Path, items: Sequence[AcquireItem], *, job_id: str, policy: Any,
            progress: Optional[Any] = None) -> List[ItemResult]:
    """Receive, verify and publish each item into the store at `root`, one
    after another in role order (the module docstring), and say what each
    came to. The job's staging, ``<root>/.incoming/<job_id>/``, is removed on
    every way out, published or
    not; one that cannot be made (a folder made read-only, a full disk) is
    each item's refusal, "The file could not be kept (...)", as a store that
    cannot be written at the publish is, and nothing is raised.

    Args:
        root: the source files folder (the store's root), resolved by the
            caller; a child never reads settings.
        items: one per role at most.
        job_id: names the staging and each receipt.
        policy: the download's destination policy
            (`src.ontology.download.DestinationPolicy`).
        progress: the job's progress (`src.utils.job_progress.JobProgress`),
            or None to report nothing.

    **The write rule first** (2026-12-16; `job_progress.job_write_apart`): the
    store is written only where Settings would allow the source files folder, so
    a `root` that is, holds or lies in the workspaces folder, the registry or the
    transfer folder set is refused before its staging is made. A data job the
    runner started had its folders kept apart when it was started, and is not
    checked again. *(Fix round 2, F9:)* the places written are compared too,
    each before anything is made: the job's staging and each role's folder here,
    a file's digest folder at its publish (`source_store.publish`). A transfer
    folder mounted whole at ``<root>/hpo`` is seen only there; checked at the
    store alone, the file's claim and its folder were made in it.

    Raises:
        ValueError: an unknown role, or a role listed twice, a release asked
            of anything but a download from one address (K01 commit 4), or a
            `root`, a staging or a role's folder the write rule refuses
            (`server_settings.KeptApart`); nothing is done.
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`), after the staging is removed; what was published
            before it stays.
    """
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.utils.job_progress import job_write_apart

    root = Path(root)
    job_write_apart(KEY_SOURCES_DIR, root, what="The source store")
    roles = [item.role for item in items]
    unknown = [role for role in roles if role not in SOURCE_ROLES]
    if unknown:
        raise ValueError(f"{unknown[0]!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    if len(set(roles)) != len(roles):
        raise ValueError("a role is listed twice; a batch gets one file per role")
    for item in items:
        if item.release is not None and (item.method != "download" or len(item.urls) != 1):
            # KG K01 commit 4 (2026-12-20): one address, so no other release is ever tried.
            raise ValueError(f"{item.role}: a release is fetched from one address, never a fallback")
    staging = root / INCOMING / job_id
    job_write_apart(KEY_SOURCES_DIR, staging, what="The source files' staging")
    for role in roles:
        job_write_apart(KEY_SOURCES_DIR, root / role, what=f"The {role} files' folder")
    ordered = sorted(items, key=lambda item: SOURCE_ROLES.index(item.role))
    results: List[ItemResult] = []
    try:
        for item in ordered:
            results.append(_acquire_one(root, staging, item, job_id=job_id, policy=policy,
                                        progress=progress))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return results
