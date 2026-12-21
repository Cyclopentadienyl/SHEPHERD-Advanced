"""
The source store: the raw files a build reads, kept once by content
====================================================================
The Datasets round (T02; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.6). Datasets › Sources gets each of the four source files a build reads
(`src.config.kg_sources.SOURCE_ROLES`) by a download or a file in the import
folder (`src.kg.acquire`; a file sent from the browser too, until the owner's
rule of 2026-12-01 retired that way in on 2026-12-02), and keeps it here,
under the source files folder (`src.config.server_settings.sources_directory`):

::

    <sources_dir>/
      .incoming/                           staging the acquisition owns (never listed here)
      <role>/<sha256>/<canonical name>     hp.obo|hp.owl, mondo.obo|mondo.owl,
                                           phenotype.hpoa, genes_to_phenotype.txt
      <role>/<sha256>/receipt-<YYYYmmddTHHMMSSZ>-<job_id>.json   one per acquisition

**Content-addressed and immutable.** A file is named by the SHA-256 of its
bytes, so identical bytes are one file however often they are acquired (each
acquisition adds a receipt), and different bytes are a new directory that
leaves the old one untouched. Nothing here versions, migrates, rewrites or
deletes a file. The canonical name keeps the provenance ``filename`` a build
records the same as a CLI build's, and no name a user gave becomes a server
path.

**A receipt is how a file was acquired**, never what it is: the method
(``download``, ``upload``, ``server_file``, ``adopted``), where from (the
requested URL without credentials, the import-folder name, a sent file's name
on an older ``upload`` receipt; none for an adoption), the redirect hops without their signed queries,
the verification level reached and the counts the check found. It joins a
workspace's provenance by the digest: a workspace records its sources'
digests (`src.kg.provenance`) and never refers to this store, so a workspace
keeps its identity whether the store keeps the file or not, and a file with no
receipt reads as "origin unknown". A receipt is written once, under a name
unique to its job, and never rewritten.

**Why this is not a second registry**: it holds raw inputs one layer below the
workspaces, with no labels, kinds, ledger or commit protocol; its only
identity is the content digest provenance already records (§3).

**Never an ontology root.** The files sit two levels down, and the ontology
candidate search is top-level only (`src.ontology.resolver`), so pointing an
ontology root at this folder finds nothing in it.

**Reading the store hashes nothing.** `list_store` takes stats and reads the
small receipts; `resolve` checks the directory, the file and a receipt and
returns the path; a build compares the bytes it parses with the digest it was
given (`expect_sha256`, the build lane). Only `publish` writes, after the file
has been checked (`src.kg.acquire.verify_source`), and it hashes a file the
store already keeps under that digest before it adds a receipt to it (review
fix DS-R3, 2026-12-01). **What a receipt carries is plain data**
(`read_receipt`, review fix DS-R1, 2026-12-01). **A read the system refuses**
while the store is listed (a digest folder's listing, a receipt's read, the
file's check) is the entry's problem in our words: its stage, the class and
the next step for the administrator (`src.config.system_refusals`), never the
system's text, which went to every viewer's Sources row and Details; the
exception goes to the service log once, where it is caught (N3, BACKLOG 122;
Codex's R9 review of 2026-12-20). The other entries stay usable, and the next
listing reads it again. *Since its fix round 1 (2026-12-20):* a role's folder, or a
digest folder's check, the system refuses is an entry of that role too
(`list_store`; it had emptied the whole listing), and a Get whose kept copy has
such a read refused beside it is refused by the read's class with the
administrator's step (`READ_REFUSED`), never as a receipt to remove. *Since its
fix round 3 (2026-12-20):* `resolve` never raises an `OSError` (a refused check
of the digest's folder had raised the system's error out of an export's plan
and a build's check), and its refusal of a read the system refused carries the
read's class as its cause (`READ_REFUSED`), so its readers tell a file whose read
was refused from one not kept. *Since its fix round 7 (2026-12-21):* an entry's
reads refused by two classes (its two receipts' reads) say their facts, then each
distinct next step once, its own sentence (`system_refusals.said_together`; they
were joined by "; ", "…then try again.; Ask …"), and every distinct step is a field
(`StoredSource.steps`, `SourceRefused.steps`) for a reader that says the steps apart.

**A file from a package** (the package round, 2026-12-01;
`docs/working/packages/SPEC.md` A.3, C.3) is acquired as any import-folder
file is, method ``server_file``, its locator ``<package>/sources/<file>``
(`package_locator`). `METHODS` and `RECEIPT_FORMAT` are unchanged, so an
older build reads such a receipt; a ``/`` can never occur in an import-folder
locator (one name), so the two are told apart by structure
(`is_package_locator`).

Module: src/kg/source_store.py
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.config import system_refusals
from src.config.atomic_json import write_json_atomic
from src.config.kg_sources import SOURCE_ROLES
from src.utils.checkpoint_paths import NotPlainData, plain_data, shown_path, text_problem
from src.utils.file_modes import place_new
from src.utils.fingerprint import file_sha256

logger = logging.getLogger(__name__)

__all__ = [
    "CANONICAL_NAMES",
    "GB",
    "INCOMING",
    "KEPT_COPY_DIFFERS",
    "KEPT_RECEIPT_UNUSABLE",
    "LEVELS",
    "MB",
    "METHODS",
    "READ_REFUSED",
    "READ_REFUSED_LEAD",
    "RECEIPT_FORMAT",
    "RECEIPT_IN_THE_WAY",
    "REMOVE_BY_CAUSE",
    "Receipt",
    "SIZE_LIMITS",
    "SourceRefused",
    "StoredSource",
    "canonical_name",
    "is_package_locator",
    "list_store",
    "package_locator",
    "publish",
    "read_receipt",
    "read_release_facts",
    "resolve",
    "resolve_entry",
    "way_forward",
]

#: Sizes are decimal, as the GUI shows them (INTERFACE_SPEC §4.2).
MB = 10 ** 6
GB = 10 ** 9

#: The most a source file of each role may be: at least three times today's
#: largest product per role (the OWL fallback included: 77 MB for HPO, 255 MB
#: for MONDO). It bounds disk and parse memory, and holds alike for a
#: download and an import-folder copy.
SIZE_LIMITS: Dict[str, int] = {
    "hpo": 250 * MB,
    "mondo": 1 * GB,
    "phenotype_hpoa": 250 * MB,
    "genes_to_phenotype": 250 * MB,
}

#: How far a file got, in order (INTERFACE_SPEC §2.5): every byte arrived
#: (``received``), its content is the role's format (``format_ok``), and the
#: build's own reader reads it as its role (``buildable``). Only a buildable
#: file is published.
LEVELS: Tuple[str, ...] = ("received", "format_ok", "buildable")

#: How a file was acquired, as its receipt says. **``upload`` stays readable**: a
#: file sent from the browser before the owner's rule of 2026-12-01 retired that
#: way in (2026-12-02) keeps its receipt, which reads as before; nothing writes
#: one now (`src.kg.acquire` takes no such item).
METHODS: Tuple[str, ...] = ("download", "upload", "server_file", "adopted")

#: The receipt's format, compared exactly.
RECEIPT_FORMAT = "shepherd-source-receipt/1"
#: A receipt's mode: public ontologies and annotations are not patient-level.
RECEIPT_MODE = 0o644

#: The staging directory the acquisition owns inside the store; never listed.
INCOMING = ".incoming"

#: Each role's file names, by format: the names a CLI build reads, so the
#: provenance ``filename`` of a build from the store is the same as theirs.
CANONICAL_NAMES: Dict[str, Dict[str, str]] = {
    "hpo": {"obo": "hp.obo", "owl": "hp.owl"},
    "mondo": {"obo": "mondo.obo", "owl": "mondo.owl"},
    "phenotype_hpoa": {"hpoa": "phenotype.hpoa"},
    "genes_to_phenotype": {"txt": "genes_to_phenotype.txt"},
}

_DIGEST = re.compile(r"[0-9a-f]{64}")
_RECEIPT_NAME = re.compile(r"receipt-\d{8}T\d{6}Z-[A-Za-z0-9_.-]{1,128}\.json")
#: The most a receipt file may be: it is a few hundred bytes.
_RECEIPT_MAX_BYTES = 64 * 1024
_RECEIPT_FIELDS = ("format", "role", "sha256", "size_bytes", "filename", "declared_version",
                   "verification", "method", "locator", "resolved", "counts", "acquired_at",
                   "job_id")
#: **A receipt's release facts** (KG K01, BACKLOG 123, 2026-12-20; the K01-K03 design,
#: D1.5): optional, never required (`_RECEIPT_FIELDS` is unchanged, so every older
#: version reads such a receipt), written after the 13 and read only when present.
_RELEASE_FIELDS = ("release", "release_basis", "release_request", "product", "release_rule")


#: Why `publish` refused a checked file, as a code a page chooses the way
#: forward by (`SourceRefused.cause`; review fixes R12S-3 and R12S-4,
#: 2026-12-01). The store's reason states the fact; the way forward is chosen
#: by the cause (`way_forward`, *since review fix R12S-R4, 2026-12-01*: the one
#: table the Sources page and the ``acquire_sources`` command both read).
#: The copy already kept under the digest's name is not those bytes (it does not
#: hash to its name, or is not a regular file): until it is removed, getting the
#: file again is refused the same way.
KEPT_COPY_DIFFERS = "kept_copy_differs"
#: The copy kept under the digest is those bytes, and a receipt beside it cannot
#: be used (it is not a receipt this store wrote, names another file or describes
#: other bytes): the store lists that file not usable whatever receipt is added,
#: so none is, until that receipt is removed. A receipt the system refused to read
#: is not this cause (`READ_REFUSED`; N3 fix round 1, F1, 2026-12-20).
KEPT_RECEIPT_UNUSABLE = "kept_receipt_unusable"

#: **The first words of a `KEPT_RECEIPT_UNUSABLE` refusal**: the fact and its
#: consequence (``{copy}``: the kept copy's first 12 digest characters), short
#: enough that a page's one-line lead holds them whole (review fix R12S-R3,
#: 2026-12-01). The reason goes on with "no receipt was added" and each
#: receipt's own why, which a page shows under its details: put first, that why
#: (a 60-character file name and a field code) filled the lead, which was cut
#: before the consequence.
RECEIPT_IN_THE_WAY = "the copy kept as {copy} is not usable while a receipt beside it cannot be used"

#: **What is in the way, by cause, and must be removed** before the file is got
#: again, which is refused the same way until then: the first half of the way
#: forward (`way_forward`). R12S-4 moved it out of the store's reason into the
#: Sources page; *since review fix R12S-R4 (2026-12-01)* it is here, beside the
#: codes, so the page and the ``acquire_sources`` command an operator runs by
#: hand say the same thing (the command had been left with the fact alone).
REMOVE_BY_CAUSE: Dict[str, str] = {
    KEPT_COPY_DIFFERS: "Remove that copy from the source files folder",
    KEPT_RECEIPT_UNUSABLE: "Remove that receipt from the source files folder",
}

#: **A read of the digest's folder the system refused while a file was kept**
#: (its listing, a receipt's read, the file's check: `StoredSource.refused`), one
#: cause a class (`system_refusals.CLASSES`; N3 fix round 1, F1, 2026-12-20).
#: Nothing is in the way that a removal mends: a receipt the system refused to
#: read may be valid, and removing it loses its provenance. It had been said as a
#: receipt in the way (`KEPT_RECEIPT_UNUSABLE`), whose way forward, "Remove that
#: receipt …", disagreed with the receipt's own next step. Its way forward is the
#: class's next step for the administrator (`way_forward`).
READ_REFUSED: dict[str, str] = {refused: f"kept_read_refused_{refused}"
                                for refused in system_refusals.CLASSES}
_REFUSED_BY_CAUSE = {cause: refused for refused, cause in READ_REFUSED.items()}
#: **The first words of a `READ_REFUSED` refusal**, by its cause: the fact, its
#: consequence and the read's class (``{copy}``: the kept copy's first 12 digest
#: characters), short enough for a page's one-line lead, as `RECEIPT_IN_THE_WAY`
#: is; which read was refused, naming it, follows them.
READ_REFUSED_LEAD: dict[str, str] = {
    cause: ("the copy kept as {copy} is not usable while its folder cannot be read "
            f"({system_refusals.words(refused, system_refusals.READ)})")
    for refused, cause in READ_REFUSED.items()}


def way_forward(cause: Optional[str], then: str = "retry") -> Optional[str]:
    """**The way forward from a refusal whose `cause` names what is in the way**
    (`REMOVE_BY_CAUSE`), as one sentence: remove it, then `then` (``retry``;
    the Sources page says "add the file from the import folder" for an older
    record's file sent from a browser, which is not retried); for a read the
    system refused (`READ_REFUSED`), its class's next step for the administrator,
    which ends in "then try again." (N3 fix round 1, F1). None for a refusal with
    no such cause, whose ways forward are the surface's own."""
    if not isinstance(cause, str):
        return None
    if cause in _REFUSED_BY_CAUSE:
        return system_refusals.next_step(_REFUSED_BY_CAUSE[cause])
    remove = REMOVE_BY_CAUSE.get(cause)
    return f"{remove}, then {then}." if remove else None


class SourceRefused(Exception):
    """A source file is not kept, or not usable: why, in words an operator can
    act on, how far it got (`level_reached`: one of `LEVELS`, or None when
    nothing arrived whole) and, where a page's way forward depends on it, what
    is in the way (`cause`: `KEPT_COPY_DIFFERS`, `KEPT_RECEIPT_UNUSABLE`, a
    read the system refused by its class, `READ_REFUSED`, or None). The reason
    states the fact only; the way forward is the page's. `resolve_entry`'s refusal
    of reads the system refused says their steps after the facts, each once, and
    holds them in `steps` (the entry's, `StoredSource.steps`; N3 fix round 7), so a
    reader that says them apart never splits the words; () for any other."""

    def __init__(self, reason: str, *, level_reached: Optional[str] = None,
                 cause: Optional[str] = None, steps: tuple[str, ...] = ()):
        super().__init__(reason)
        self.reason = reason
        self.level_reached = level_reached
        self.cause = cause
        self.steps = tuple(steps)


def package_locator(package: str, filename: str) -> str:
    """**What a receipt says a package's source file came from**:
    ``<package>/sources/<filename>``, the package's folder name and the file's
    canonical name (`docs/working/packages/SPEC.md` decision 5). Never a
    server path: the transfer folder is not in it."""
    return f"{package}/sources/{filename}"


def is_package_locator(locator: Any) -> bool:
    """Whether a ``server_file`` receipt's `locator` names a package's file
    (`package_locator`) rather than an import-folder file: only the former
    holds a ``/``, since an import-folder locator is one name."""
    return isinstance(locator, str) and "/" in locator


def canonical_name(role: str, form: Optional[str] = None) -> str:
    """The store's file name for `role` in `form` (``"obo"`` or ``"owl"`` for
    an ontology; the annotation roles have one form)."""
    names = CANONICAL_NAMES.get(role)
    if names is None:
        raise ValueError(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    if form is None and len(names) == 1:
        return next(iter(names.values()))
    if form not in names:
        raise ValueError(f"{role} has no {form!r} form ({', '.join(names)})")
    return names[form]


@dataclass(frozen=True)
class Receipt:
    """One acquisition of one stored file (the module docstring). Plain data:
    no field holds a credential or a signed query (`locator` and `resolved`
    are credential-stripped before they get here)."""

    role: str
    sha256: str
    size_bytes: int
    filename: str
    declared_version: Optional[str]
    verification: str
    method: str
    locator: Optional[str]
    resolved: Tuple[str, ...]
    counts: Mapping[str, int]
    acquired_at: str
    job_id: str
    format: str = RECEIPT_FORMAT
    #: **The release facts** (`_RELEASE_FIELDS`; KG K01, BACKLOG 123, 2026-12-20; the
    #: K01-K03 design, D1.5): the release (``YYYY-MM-DD``) by `release_rule`
    #: (``release-of/1``), how it is known (`kg_sources.RELEASE_BASES`), what a release
    #: Get asked for, and what the file was got as (the delivering address's last part,
    #: or an import-folder or Check file's name; the method says which). None: not
    #: recorded (every receipt written before K01).
    release: str | None = None
    release_basis: str | None = None
    release_request: str | None = None
    product: str | None = None
    release_rule: str | None = None
    #: The release facts a receipt holds that this version cannot read (`read_receipt`),
    #: each None here: "not readable", never a reason the file is not usable.
    unreadable: tuple[str, ...] = ()
    #: **The file this receipt was read from** (`read_receipt`; None for one not read, a
    #: new receipt, which `publish` names by `file_name`): what a build record names it by
    #: (K01 fix round 3, K01-P2-2, 2026-12-21; its fields, the job's id among them, need
    #: not give that name back). Never written into a receipt.
    name: str | None = None

    def as_json(self) -> Dict[str, Any]:
        """The receipt as its file holds it: the 13 fields, then the release facts
        when it records any (a receipt written before K01 records none, and reads as
        its file holds it), and the facts it could not read named in ``unreadable``,
        which no receipt written here holds."""
        data = asdict(self)
        data["resolved"] = list(self.resolved)
        data["counts"] = dict(self.counts)
        out = {name: data[name] for name in _RECEIPT_FIELDS}
        if self.unreadable or any(data[name] is not None for name in _RELEASE_FIELDS):
            out.update({name: data[name] for name in _RELEASE_FIELDS})
        if self.unreadable:
            out["unreadable"] = list(self.unreadable)
        return out

    def file_name(self) -> str:
        """``receipt-<YYYYmmddTHHMMSSZ>-<job_id>.json``, from `acquired_at`."""
        stamp = re.sub(r"[-:]", "", self.acquired_at)
        return f"receipt-{stamp}-{self.job_id}.json"


@dataclass(frozen=True)
class StoredSource:
    """One digest directory of the store as read now: its file (None when it
    holds none), the file's size, its receipts (oldest first) and why it is not
    usable (`problem`, None when it is). A file with no receipt is listed with
    no problem: it is complete and of unknown origin (a publish interrupted
    before its receipt), and Check adopts it. **A problem of an entry whose
    file was read (`size_bytes` known) is its receipts' alone**, each naming
    its receipt (`_digest_entry`); any other problem leaves `size_bytes`
    None. **A read the system refused** while the entry was read (its listing, a
    receipt's read, the file's check) leaves its class in `refused`
    (`system_refusals.CLASSES`; the first, when several were), None when none
    was (N3 fix round 1, F1), and **each distinct next step** of those reads in
    `steps`, in the order met, which the problem says after its facts, each once,
    its own sentence (`system_refusals.said_together`; N3 fix round 7, P7-1 and
    P6-4, 2026-12-21): a reader that says the steps apart takes them from here and
    the facts by them (`system_refusals.facts_of`), never by a split of the words.
    **A role's folder the system refused to list or check** is one entry of that
    role with no digest (``sha256`` empty), no file and its problem (`list_store`;
    fix round 1, F2)."""

    role: str
    sha256: str
    path: Optional[Path]
    size_bytes: Optional[int]
    receipts: Tuple[Receipt, ...] = ()
    problem: Optional[str] = None
    refused: str | None = None
    steps: tuple[str, ...] = ()

    @property
    def filename(self) -> Optional[str]:
        return self.path.name if self.path is not None else None

    @property
    def buildable(self) -> bool:
        """Usable by a build: no problem, and a receipt says it reached
        ``buildable``."""
        return self.problem is None and any(r.verification == "buildable" for r in self.receipts)

    @property
    def declared_version(self) -> Optional[str]:
        """The version the newest receipt says the file declares (None: none
        declared, or no receipt)."""
        return self.receipts[-1].declared_version if self.receipts else None


def read_release_facts(data: Mapping[str, Any]) -> dict[str, Any]:
    """**A receipt's release facts as this version reads them** (`_RELEASE_FIELDS`;
    KG K01, BACKLOG 123, 2026-12-20; the K01-K03 design, D1.5, R6), in a receipt file
    and in a build record's copy of one (`artifacts.build_sources_problem`; K01 fix
    round 1, K01-P1-1, 2026-12-20): each read only
    when present, a JSON string or null. One that is not (another type, empty text,
    a release or request that is not ``YYYY-MM-DD``, a basis that is not one of
    `kg_sources.RELEASE_BASES`, a basis that disagrees with its release, a release
    with no basis it reads), and the release and its basis of a `release_rule` that
    is not ``release-of/1``, one it cannot read or none ("written by another version:
    not read"; K01 fix round 2, K01-P2-1, 2026-12-20), and a ``requested`` release
    beside another request or none (it is the release a release Get asked for; K01
    fix round 3, K01-P3-2, 2026-12-21), read None and are named in
    ``unreadable``. **Never a reason the receipt is not read**: the file stays usable
    as before."""
    from src.config.kg_sources import RELEASE_BASES, RELEASE_RULE, RELEASE_TEXT

    facts: dict[str, Any] = {}
    unreadable: list[str] = []
    for name in _RELEASE_FIELDS:
        value = data.get(name)
        if value is not None and not (isinstance(value, str) and value and len(value) <= 4096):
            unreadable.append(name)
            value = None
        facts[name] = value

    def refuse(*names: str) -> None:
        for name in names:
            if name not in unreadable:
                unreadable.append(name)
            facts[name] = None

    for name in ("release", "release_request"):
        if facts[name] is not None and not RELEASE_TEXT.fullmatch(facts[name]):
            refuse(name)
    if facts["release_basis"] is not None and facts["release_basis"] not in RELEASE_BASES:
        refuse("release_basis")
    # A release and its basis are read only under the rule this version knows, and only together
    # (K01 fix round 2, K01-P2-1, 2026-12-20): a rule it cannot read, or none beside a release or a
    # basis, is not RELEASE_RULE, as the trio's reader holds; a release whose basis it cannot read, or
    # that has none, is not read either.
    if facts["release_rule"] != RELEASE_RULE and any(
            data.get(name) is not None for name in ("release_rule", "release", "release_basis")):
        refuse("release", "release_basis")
    basis, release = facts["release_basis"], facts["release"]
    if (release is not None) != (basis in ("declared", "requested")):
        refuse("release", "release_basis")
    # A requested release is the release a release Get asked for (D1.5), so it is read only beside
    # that request (K01 fix round 3, K01-P3-2, 2026-12-21).
    if basis == "requested" and release != facts["release_request"]:
        refuse("release", "release_basis")
    facts["unreadable"] = tuple(name for name in _RELEASE_FIELDS if name in unreadable)
    return facts


def read_receipt(path: Path) -> Receipt:
    """One receipt file, read once and checked: the format, every field and
    its type, the role and the method. Never a provenance input: it says how a
    file was acquired, and a build reads the file itself.

    **What it carries is plain data** (`checkpoint_paths.plain_data`, the one
    rule for a value read from a file that an answer carries; review fix
    DS-R1, 2026-12-01): every string a field holds, a list's items and a
    mapping's keys among them, is text. JSON's escapes let a file hold a lone
    surrogate (``"\\ud800"``), which no answer can encode: a receipt holding
    one in its declared version was read as fine, and the Sources view's
    whole answer failed with it, the other files' rows too. Such a receipt is
    not read, its reason naming the field, never the value; the store lists
    that as its file's problem (`_digest_entry`), and every other file as
    before. Valid text of every script stays as it was written.

    Raises:
        ValueError: why the file is not a receipt this store wrote, in words
            that never name it: its one caller, `_digest_entry`, names the
            receipt by its file name (the folder is the digest's, which the
            page shows already; review fix R12S-7, 2026-12-01).
        OSError: it cannot be read.
    """
    path = Path(path)
    with path.open("rb") as handle:
        raw = handle.read(_RECEIPT_MAX_BYTES + 1)
    if len(raw) > _RECEIPT_MAX_BYTES:
        raise ValueError("it is larger than a receipt")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"it is not JSON ({type(exc).__name__})") from None
    # The rule first and alone, over the whole file (review fix R12S-R3-N2,
    # 2026-12-01): a lone surrogate in a field's name or in its format read as
    # a missing field or another format, and one in a field no row shows passed.
    try:
        plain_data(data)
    except NotPlainData as exc:
        raise ValueError(str(exc)) from None
    if not isinstance(data, dict) or data.get("format") != RECEIPT_FORMAT:
        raise ValueError(f"it is not a {RECEIPT_FORMAT} receipt")
    missing = [name for name in _RECEIPT_FIELDS if name not in data]
    if missing:
        raise ValueError(f"it lacks {', '.join(missing)}")

    def text(name: str, *, optional: bool = False) -> Optional[str]:
        value = data[name]
        if value is None and optional:
            return None
        if not isinstance(value, str) or not value or len(value) > 4096:
            raise ValueError(f"{name} is not text")
        return value

    role = text("role")
    if role not in SOURCE_ROLES:
        raise ValueError(f"{role!r} is not a source role")
    method = text("method")
    if method not in METHODS:
        raise ValueError(f"{method!r} is not an acquisition method")
    verification = text("verification")
    if verification not in LEVELS:
        raise ValueError(f"{verification!r} is not a verification level")
    sha256 = text("sha256")
    if not _DIGEST.fullmatch(sha256):
        raise ValueError("sha256 is not a SHA-256")
    size = data["size_bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("size_bytes is not a size")
    resolved = data["resolved"]
    if not isinstance(resolved, list) or not all(isinstance(r, str) for r in resolved):
        raise ValueError("resolved is not a list of addresses")
    counts = data["counts"]
    if not isinstance(counts, dict) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in counts.items()):
        raise ValueError("counts is not a mapping of counts")
    return Receipt(**read_release_facts(data), name=path.name, role=role, sha256=sha256,
                   size_bytes=size, filename=text("filename"),
                   declared_version=text("declared_version", optional=True),
                   verification=verification, method=method,
                   locator=text("locator", optional=True), resolved=tuple(resolved),
                   counts=dict(counts), acquired_at=text("acquired_at"), job_id=text("job_id"))


def _refused(exc: OSError, verb: str, what: str) -> tuple[str, str]:
    """A read of the store the system refused (N3): its class in our words for `verb`
    and its next step (`system_refusals.refused_words`); `what` (the stage and its
    place) and the exception written to the service log here, once, **marked as said**
    (`system_refusals.SAID`; K01 part 2, fix round 4, the fourth probe's I; BACKLOG 123,
    2026-12-21): every caller says the refusal by its class, so a job's tail keeps the
    traceback for the service log alone. Until then a store refusal that began after the
    service's start check put "An unexpected error … Ref: PermissionError" in the build job's
    record, status and tail beside the store's own words."""
    said, step = system_refusals.refused_words(exc, verb)
    logger.warning("%s (%s).", what, said, exc_info=exc, extra={system_refusals.SAID: True})
    return said, step


def _digest_entry(root: Path, role: str, directory: Path) -> StoredSource:
    """One digest directory, read by stats and its receipts; never hashed. A read the
    system refuses is its problem in our words (the module docstring): its stage and the
    class, then, after the entry's problems, each distinct next step once, its own
    sentence (`system_refusals.said_together`), the steps kept in `StoredSource.steps`
    (N3 fix round 7, P7-1 and P6-4: they were joined by "; " after their full stops, and a
    refused check of the file after a refused receipt said the check alone)."""
    sha256 = directory.name
    if text_problem(sha256) is not None:
        # A name the file system listed that is not text (a byte that is not
        # UTF-8): never a digest, so nothing in it is read, and it is shown
        # with backslash escapes (`checkpoint_paths.shown_path`, BACKLOG 66's
        # rule), since no answer can carry the name itself (review fix DS-R1).
        shown = shown_path(sha256)
        return StoredSource(role, shown, None, None,
                            problem=f"{shown} is not a content digest, so it is not a stored file")
    known = set(CANONICAL_NAMES[role].values())
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        said, step = _refused(exc, system_refusals.LIST, f"{directory} cannot be listed")
        return StoredSource(role, sha256, None, None,
                            problem=f"{_digest_folder(role, sha256)} cannot be listed ({said}); "
                                    f"{step}",
                            refused=system_refusals.cause_class(exc), steps=(step,))
    files = [p for p in entries if p.name in known]
    receipt_paths = [p for p in entries if _RECEIPT_NAME.fullmatch(p.name)]
    receipts: List[Receipt] = []
    problems: List[str] = []
    steps: list[str] = []
    refused: str | None = None
    for receipt_path in receipt_paths:
        try:
            receipt = read_receipt(receipt_path)
        except OSError as exc:
            said, step = _refused(exc, system_refusals.READ,
                                  f"The receipt {receipt_path} cannot be read")
            problems.append(f"the receipt {receipt_path.name} cannot be read ({said})")
            steps += [step] if step not in steps else []
            refused = refused or system_refusals.cause_class(exc)
            continue
        except ValueError as exc:
            problems.append(f"the receipt {receipt_path.name} cannot be read ({exc})")
            continue
        if receipt.role != role or receipt.sha256 != sha256:
            problems.append(f"the receipt {receipt_path.name} names another file")
            continue
        receipts.append(receipt)
    receipts.sort(key=lambda r: (r.acquired_at, r.job_id))
    if not _DIGEST.fullmatch(sha256):
        return StoredSource(role, sha256, None, None, tuple(receipts),
                            f"{directory.name} is not a content digest, so it is not a stored file")
    if len(files) != 1:
        what = "no file" if not files else f"{len(files)} files ({', '.join(p.name for p in files)})"
        return StoredSource(role, sha256, None, None, tuple(receipts),
                            f"the directory for {sha256[:12]} holds {what}, not one {role} file")
    path = files[0]
    try:
        info = path.lstat()
    except OSError as exc:
        said, step = _refused(exc, system_refusals.CHECK, f"{path} cannot be checked")
        problems.append(f"{path.name} cannot be checked ({said})")
        steps += [step] if step not in steps else []
        return StoredSource(role, sha256, path, None, tuple(receipts),
                            system_refusals.said_together(problems + steps),
                            refused=refused or system_refusals.cause_class(exc),
                            steps=tuple(steps))
    if not os.path.isfile(path) or path.is_symlink():
        return StoredSource(role, sha256, path, None, tuple(receipts),
                            f"{path.name} is not a regular file")
    for receipt in receipts:
        if receipt.size_bytes != info.st_size or receipt.filename != path.name:
            # Named by the file read (`Receipt.name`, as a build names it since K01 fix round
            # 3), never by the name its fields would give a new one (`file_name()`, until
            # 2026-12-21: a receipt whose file name its fields do not give back was named as
            # another).
            problems.append(f"the receipt {receipt.name} describes {receipt.size_bytes:,} "
                            f"bytes named {receipt.filename}, and the file is {info.st_size:,} "
                            f"bytes named {path.name}")
    return StoredSource(role, sha256, path, info.st_size, tuple(receipts),
                        system_refusals.said_together(problems + steps) if problems else None,
                        refused, tuple(steps))


#: A folder's stage in a refusal's subject, by what the system refused (`_unlisted`).
_STAGE = {system_refusals.CHECK: "cannot be checked", system_refusals.LIST: "cannot be listed"}


def _digest_folder(role: str, name: str) -> str:
    """**A digest's folder as a refusal names it**: by the file it holds, its role and digest
    ("the directory for the hpo file 620f4c4f08ec"), never by its server path (K01 part 2, fix
    round 5, the fifth probe's F4; BACKLOG 123, 2026-12-21). A build's ``--source`` refusal said
    "<root>/hpo/<sha256> cannot be listed (…)" in its last words, its job record and status, and
    the build form's "Not built" line read "a server path cannot be listed", naming no file; the
    Sources page and an export's plan said the folder by its path under the store's. A folder
    whose name is no digest is named by that name."""
    if _DIGEST.fullmatch(name):
        return f"the directory for the {role} file {name[:12]}"
    return f"the directory {name}"


def _unlisted(role: str, sha256: str, place: Path, exc: OSError, verb: str) -> StoredSource:
    """A folder of the store the system refused to `verb` (`system_refusals.CHECK`,
    `LIST`) while the store was listed: an entry of `role` with no file, its problem
    the stage, the class and the next step, with its class; logged here, once. A digest's
    folder (`sha256` given) is named by its file (`_digest_folder`; fix round 5, F4), a role's
    folder as before."""
    what = f"{place} {_STAGE[verb]}"
    said, step = _refused(exc, verb, what)
    named = f"{_digest_folder(role, sha256)} {_STAGE[verb]}" if sha256 else what
    return StoredSource(role, sha256, None, None, problem=f"{named} ({said}); {step}",
                        refused=system_refusals.cause_class(exc), steps=(step,))


def list_store(root: Path) -> List[StoredSource]:
    """Every digest directory under `root`, role by role in `SOURCE_ROLES`
    order and by digest within a role, each with its file, its size and its
    receipts, or why it is not usable. Stats and the small receipt reads only:
    nothing is hashed. Hidden entries (`INCOMING` among them) and anything
    that is not a role directory are not listed.

    **A folder the system refuses to check or list is said where it is** (N3 fix
    round 1, F2, 2026-12-20): a role's folder is one entry of that role with no
    digest (`StoredSource`), a digest folder whose check is refused one entry of
    that digest, each with its stage, class and next step, logged once; the other
    roles and digests are listed as ever. One role's folder had raised out of the
    whole listing, so every role's files went unlisted while a build could still
    read them. Nothing here raises for a read the system refuses.
    """
    root = Path(root)
    out: List[StoredSource] = []
    for role in SOURCE_ROLES:
        directory = root / role
        try:
            if not directory.is_dir():
                continue
        except OSError as exc:
            out.append(_unlisted(role, "", directory, exc, system_refusals.CHECK))
            continue
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            out.append(_unlisted(role, "", directory, exc, system_refusals.LIST))
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if not entry.is_dir():
                    continue
            except OSError as exc:
                if text_problem(entry.name) is not None:
                    # Never read, as `_digest_entry` says such a name.
                    out.append(_digest_entry(root, role, entry))
                else:
                    out.append(_unlisted(role, entry.name, entry, exc, system_refusals.CHECK))
                continue
            out.append(_digest_entry(root, role, entry))
    return out


def resolve(root: Path, role: str, sha256: str) -> Path:
    """The stored file of `role` with digest `sha256`, for a build: its
    directory is there, it holds one regular file whose size its receipts
    agree with, and a receipt says it reached ``buildable``. Nothing is
    hashed: the build compares the bytes it parses with `sha256`.

    Raises:
        SourceRefused: no such file, or it is not usable (why).
    """
    return resolve_entry(root, role, sha256).path


def resolve_entry(root: Path, role: str, sha256: str) -> StoredSource:
    """`resolve`'s checks, and the entry they passed (its file, size and
    receipts, as `list_store` reads it): for a caller that also says how the
    file was acquired (a package's record, `src.evaluation.package_transfer`).
    Nothing is hashed.

    **Never an `OSError`** (N3 fix round 3, P3-3, 2026-12-20): a check of the
    digest's folder the system refuses is said at its stage, by its class, with
    the next step, as `list_store` says it (`_unlisted`), logged once; it had
    raised the system's error out of every reader (an export's plan, a build's
    check). **A read the system refused is told from a file not kept** (P3-1,
    P3-2): its `SourceRefused.cause` is the read's class (`READ_REFUSED`), so a
    reader says the refusal, never "not kept here"; any other refusal has none.

    Raises:
        SourceRefused: no such file, or it is not usable (why).
    """
    if role not in SOURCE_ROLES:
        raise SourceRefused(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    if not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
        raise SourceRefused(f"{str(sha256)[:80]!r} is not a SHA-256 digest")
    directory = Path(root) / role / sha256
    try:
        kept = directory.is_dir()
    except OSError as exc:
        entry = _unlisted(role, sha256, directory, exc, system_refusals.CHECK)
        raise SourceRefused(str(entry.problem),
                            cause=READ_REFUSED[system_refusals.cause_class(exc)],
                            steps=entry.steps) from None
    if not kept:
        raise SourceRefused(f"no {role} file with the digest {sha256[:12]} is kept in {root}")
    entry = _digest_entry(Path(root), role, directory)
    if entry.problem is not None:
        raise SourceRefused(entry.problem, cause=READ_REFUSED[entry.refused]
                            if entry.refused is not None else None, steps=entry.steps)
    if not entry.buildable:
        raise SourceRefused(f"the {role} file {sha256[:12]} has no receipt saying it was "
                            "checked as buildable; Check it first")
    return entry


#: What a file kept under a digest's name is when its bytes are not that
#: digest's (`_kept_problem`; review fix DS-R3).
_KEPT_DIFFERS = "does not match its digest"


def _kept_problem(target: Path, receipt: Receipt) -> Optional[Tuple[str, Optional[str]]]:
    """Why the entry already at `target`, the name `receipt`'s digest gives
    its file, is not the bytes `receipt` describes, as words a reason goes on
    from with its cause (`KEPT_COPY_DIFFERS` when it is another file or not a
    file; the read's class, `READ_REFUSED`, when the system refused to let it be
    looked at, which removing it may not mend), or None when it is those bytes: a regular file (never followed
    through a link) of the receipt's size whose bytes hash to the receipt's
    digest. The size is compared first, so a file of another size is never
    read. **A check or read of it the system refused** is said by its class, its
    cause that class's (`READ_REFUSED`, whose way forward is the administrator's
    step), the exception logged here once (N3 fix round 5, 2026-12-20: it had
    said the system's text, "cannot be checked (Permission denied)", with no
    cause)."""
    try:
        info = target.lstat()
    except OSError as exc:
        said, _step = _refused(exc, system_refusals.CHECK, f"The kept copy {target} cannot "
                               "be checked")
        return f"cannot be checked ({said})", READ_REFUSED[system_refusals.cause_class(exc)]
    if not stat.S_ISREG(info.st_mode):
        return "is not a regular file", KEPT_COPY_DIFFERS
    if info.st_size != receipt.size_bytes:
        return _KEPT_DIFFERS, KEPT_COPY_DIFFERS
    try:
        digest = file_sha256(target)
    except OSError as exc:
        said, _step = _refused(exc, system_refusals.READ, f"The kept copy {target} cannot "
                               "be read")
        return f"cannot be read ({said})", READ_REFUSED[system_refusals.cause_class(exc)]
    return (_KEPT_DIFFERS, KEPT_COPY_DIFFERS) if digest != receipt.sha256 else None


def _write_rule(directory: Path) -> None:
    """**The write rule at the place a file is kept** (fix round 2 of the write
    rule, F9, 2026-12-16; `job_progress.job_write_apart`): its digest folder,
    ``<root>/<role>/<sha256>``, only where Settings would allow the source files
    folder, so a folder mounted whole below the store is seen where the file
    lands. A data job the runner started had its places compared when it was
    started.

    Raises:
        SourceRefused: the place overlaps a folder the source files folder is kept
            apart from, in the rule's words; nothing was made."""
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.config.server_settings import DirectoryRefused
    from src.utils.job_progress import job_write_apart

    try:
        job_write_apart(KEY_SOURCES_DIR, directory, what="The source file's folder")
    except DirectoryRefused as exc:
        raise SourceRefused(f"{exc} Nothing was kept.", level_reached="buildable") from None


def publish(root: Path, role: str, staged: Path, receipt: Receipt) -> StoredSource:
    """Keep the checked file `staged` as `<root>/<role>/<sha256>/<name>` and
    add its receipt. **In this order:**

    1. Place the file without replacing anything (`file_modes.place_new`: a
       hard link, or an exclusive claim then a rename). If a file is already
       there, only a receipt is added, and only when it holds the receipt's
       bytes (`_kept_problem`).
    2. Read the digest's folder as the store lists it (`_digest_entry`): a
       receipt is added only to an entry that one makes usable.
    3. Write the receipt (`write_json_atomic`, `RECEIPT_MODE`) under its own
       name (`Receipt.file_name`): **the commit point** for "usable".
    4. Remove the staged name.

    A crash between 1 and 3 leaves a complete, digest-named file with no
    receipt: listed as of unknown origin and adoptable by Check, never
    usable by a build until then. The caller has checked the file and taken
    `receipt.sha256` from the bytes it wrote or read.

    **A file already kept under the digest is hashed before it is reused**
    (review fix DS-R3, 2026-12-01): its size alone was compared, so a kept
    file damaged without a change of size was taken for the same bytes, and
    getting the right file again added a receipt saying "buildable" to the
    damaged one and dropped the right one. Now the kept file must be a
    regular file that hashes to the digest it is named for
    (`fingerprint.file_sha256`, as the cohort registry checks a kept source,
    `cohort_registry._keep_source`); anything else is refused, nothing is
    replaced and no receipt is added. That one hash is the only one here, and
    only when the name is taken (the same file got again, or Check adopting
    a file of unknown origin); listing and resolving still hash nothing.
    The check is the same no-clobber rule as `cohort_registry._keep_source`
    (that one hashes with `fingerprint.read_once`, this one with
    `fingerprint.file_sha256`), and its refusal names the case: the copy
    "does not match its digest", "is not a regular file", or "cannot be
    checked" or "cannot be read" (the system's words).

    **What it returns is what the store lists** (review fix R12S-3,
    2026-12-01): before step 3 the digest's folder is read as `list_store`
    reads it, and an entry that is not usable whatever receipt is added (a
    receipt beside the file cannot be read, names another file or describes
    other bytes) is refused with the store's own reason, no receipt added. A
    new receipt beside an unusable one had been reported as kept and
    buildable while the store went on listing the file not usable, and the
    page's "Get" did nothing it could see.

    **A refusal states the fact only** (review fix R12S-4, 2026-12-01): what
    is in the way and that nothing was replaced or added, never what to do;
    `SourceRefused.cause` tells a page which of its ways forward applies
    (`way_forward`). *Since review fix R12S-R3 (2026-12-01)* a receipt in the
    way is said fact and consequence first (`RECEIPT_IN_THE_WAY`), then "no
    receipt was added", then each receipt's own why, which names it. **A read
    of the digest's folder the system refused** (its listing, a receipt's read,
    the file's check) is no receipt in the way (N3 fix round 1, F1, 2026-12-20):
    its cause is the read's class (`READ_REFUSED`), said fact, consequence and
    class first (`READ_REFUSED_LEAD`), then "no receipt was added", then which
    read, naming it; its way forward is the class's step, and the receipt, which
    may be valid, is never to be removed.

    **The write rule at its place** (fix round 2, F9; `_write_rule`): the digest
    folder is compared before it is made.

    Raises:
        SourceRefused: the receipt is not for this role, the place the write
            rule refuses (nothing made), the file kept under
            the same digest is not those bytes (nothing is replaced; cause
            `KEPT_COPY_DIFFERS`, or the read's class, `READ_REFUSED`, when the
            system refused to let it be looked at), a read
            of the digest's folder the system refused (no receipt is added; cause
            `READ_REFUSED` by its class), or a receipt kept beside it cannot be
            used (no receipt is added; cause `KEPT_RECEIPT_UNUSABLE`).
        OSError: the store cannot be written.
    """
    root, staged = Path(root), Path(staged)
    if receipt.role != role or role not in SOURCE_ROLES:
        raise SourceRefused(f"a receipt for {receipt.role} cannot be published as {role}")
    if not _DIGEST.fullmatch(receipt.sha256):
        raise SourceRefused("the receipt's sha256 is not a SHA-256 digest")
    if receipt.filename not in CANONICAL_NAMES[role].values():
        raise SourceRefused(f"{receipt.filename!r} is not a {role} file name")
    directory = root / role / receipt.sha256
    _write_rule(directory)
    os.makedirs(directory, exist_ok=True)
    target = directory / receipt.filename
    kept_as = f"the copy kept as {receipt.sha256[:12]}"
    try:
        place_new(staged, target)
    except FileExistsError:
        kept = _kept_problem(target, receipt)
        if kept is not None:
            problem, cause = kept
            # The fact only, short enough that a page's one-line lead holds it whole.
            raise SourceRefused(f"{kept_as} {problem}; nothing was replaced",
                                level_reached="buildable", cause=cause) from None
    entry = _digest_entry(root, role, directory)
    if entry.refused is not None:
        # A read of the digest's folder the system refused (N3 fix round 1, F1): nothing
        # is in the way that a removal mends, so the cause is the read's class, whose way
        # forward is the administrator's step (`way_forward`), never "Remove that
        # receipt"; the fact and its class first, then which read, naming it, without the
        # steps (`StoredSource.steps`; N3 fix round 7: taken by the field, never a split).
        cause = READ_REFUSED[entry.refused]
        facts = system_refusals.facts_of(str(entry.problem), entry.steps)
        raise SourceRefused(
            f"{READ_REFUSED_LEAD[cause].format(copy=receipt.sha256[:12])}; no receipt was "
            f"added; {facts}", level_reached="buildable", cause=cause)
    if entry.problem is not None and entry.size_bytes is not None:
        # The file is there and is those bytes; what makes the entry not usable
        # is beside it (`StoredSource`: a problem with the file's size known is
        # its receipts' alone). The fact and its consequence first, in words a
        # page's lead holds whole; each receipt's own why, naming it, after them
        # (review fix R12S-R3, 2026-12-01: put first, it filled the lead).
        raise SourceRefused(
            f"{RECEIPT_IN_THE_WAY.format(copy=receipt.sha256[:12])}; no receipt was added; "
            f"{entry.problem}", level_reached="buildable", cause=KEPT_RECEIPT_UNUSABLE)
    if entry.problem is not None:
        # Only a concurrent change to the folder reaches this: no cause, so a
        # page offers its own ways forward.
        raise SourceRefused(
            f"{entry.problem}; so {kept_as} is not usable, and no receipt was added",
            level_reached="buildable")
    receipt_path = directory / receipt.file_name()
    if receipt_path.exists():
        raise SourceRefused(f"{receipt_path} is already there; a receipt is never rewritten",
                            level_reached="buildable")
    write_json_atomic(receipt_path, receipt.as_json(), file_mode=RECEIPT_MODE)
    staged.unlink(missing_ok=True)
    return _digest_entry(root, role, directory)
