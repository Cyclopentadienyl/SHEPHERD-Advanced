"""
The source store: the raw files a build reads, kept once by content
====================================================================
The Datasets round (T02; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.6). Datasets › Sources gets each of the four source files a build reads
(`src.config.kg_sources.SOURCE_ROLES`) by a download, a file sent from the
browser or a file in the import folder (`src.kg.acquire`), and keeps it here,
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
requested URL without credentials, the sent file's name, the import-folder
name; none for an adoption), the redirect hops without their signed queries,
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
(`read_receipt`, review fix DS-R1, 2026-12-01).

Module: src/kg/source_store.py
"""
from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.config.atomic_json import write_json_atomic
from src.config.kg_sources import SOURCE_ROLES
from src.utils.checkpoint_paths import NotPlainData, plain_data, shown_path, text_problem
from src.utils.file_modes import place_new
from src.utils.fingerprint import file_sha256

__all__ = [
    "CANONICAL_NAMES",
    "GB",
    "INCOMING",
    "LEVELS",
    "MB",
    "METHODS",
    "RECEIPT_FORMAT",
    "Receipt",
    "SIZE_LIMITS",
    "SourceRefused",
    "StoredSource",
    "canonical_name",
    "list_store",
    "publish",
    "read_receipt",
    "resolve",
]

#: Sizes are decimal, as the GUI shows them (INTERFACE_SPEC §4.2).
MB = 10 ** 6
GB = 10 ** 9

#: The most a source file of each role may be: at least three times today's
#: largest product per role (the OWL fallback included: 77 MB for HPO, 255 MB
#: for MONDO). It bounds disk and parse memory, and holds alike for a
#: download, a sent file and an import-folder copy.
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

#: How a file was acquired, as its receipt says.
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


class SourceRefused(Exception):
    """A source file is not kept, or not usable: why, in words an operator can
    act on, and how far it got (`level_reached`: one of `LEVELS`, or None when
    nothing arrived whole)."""

    def __init__(self, reason: str, *, level_reached: Optional[str] = None):
        super().__init__(reason)
        self.reason = reason
        self.level_reached = level_reached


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

    def as_json(self) -> Dict[str, Any]:
        """The receipt as its file holds it."""
        data = asdict(self)
        data["resolved"] = list(self.resolved)
        data["counts"] = dict(self.counts)
        return {name: data[name] for name in _RECEIPT_FIELDS}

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
    before its receipt), and Check adopts it."""

    role: str
    sha256: str
    path: Optional[Path]
    size_bytes: Optional[int]
    receipts: Tuple[Receipt, ...] = ()
    problem: Optional[str] = None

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
        ValueError: the file is not a receipt this store wrote (naming it).
        OSError: it cannot be read.
    """
    path = Path(path)
    with path.open("rb") as handle:
        raw = handle.read(_RECEIPT_MAX_BYTES + 1)
    if len(raw) > _RECEIPT_MAX_BYTES:
        raise ValueError(f"{path} is larger than a receipt")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{path} is not JSON ({type(exc).__name__})") from None
    if not isinstance(data, dict) or data.get("format") != RECEIPT_FORMAT:
        raise ValueError(f"{path} is not a {RECEIPT_FORMAT} receipt")
    missing = [name for name in _RECEIPT_FIELDS if name not in data]
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    try:
        plain_data({name: data[name] for name in _RECEIPT_FIELDS})
    except NotPlainData as exc:
        raise ValueError(f"{path}: {exc}") from None

    def text(name: str, *, optional: bool = False) -> Optional[str]:
        value = data[name]
        if value is None and optional:
            return None
        if not isinstance(value, str) or not value or len(value) > 4096:
            raise ValueError(f"{path}: {name} is not text")
        return value

    role = text("role")
    if role not in SOURCE_ROLES:
        raise ValueError(f"{path}: {role!r} is not a source role")
    method = text("method")
    if method not in METHODS:
        raise ValueError(f"{path}: {method!r} is not an acquisition method")
    verification = text("verification")
    if verification not in LEVELS:
        raise ValueError(f"{path}: {verification!r} is not a verification level")
    sha256 = text("sha256")
    if not _DIGEST.fullmatch(sha256):
        raise ValueError(f"{path}: sha256 is not a SHA-256")
    size = data["size_bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError(f"{path}: size_bytes is not a size")
    resolved = data["resolved"]
    if not isinstance(resolved, list) or not all(isinstance(r, str) for r in resolved):
        raise ValueError(f"{path}: resolved is not a list of addresses")
    counts = data["counts"]
    if not isinstance(counts, dict) or not all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in counts.items()):
        raise ValueError(f"{path}: counts is not a mapping of counts")
    return Receipt(role=role, sha256=sha256, size_bytes=size, filename=text("filename"),
                   declared_version=text("declared_version", optional=True),
                   verification=verification, method=method,
                   locator=text("locator", optional=True), resolved=tuple(resolved),
                   counts=dict(counts), acquired_at=text("acquired_at"), job_id=text("job_id"))


def _digest_entry(root: Path, role: str, directory: Path) -> StoredSource:
    """One digest directory, read by stats and its receipts; never hashed."""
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
        return StoredSource(role, sha256, None, None,
                            problem=f"{directory} cannot be listed ({exc.strerror or exc})")
    files = [p for p in entries if p.name in known]
    receipt_paths = [p for p in entries if _RECEIPT_NAME.fullmatch(p.name)]
    receipts: List[Receipt] = []
    problems: List[str] = []
    for receipt_path in receipt_paths:
        try:
            receipt = read_receipt(receipt_path)
        except (OSError, ValueError) as exc:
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
        return StoredSource(role, sha256, path, None, tuple(receipts),
                            f"{path.name} cannot be checked ({exc.strerror or exc})")
    if not os.path.isfile(path) or path.is_symlink():
        return StoredSource(role, sha256, path, None, tuple(receipts),
                            f"{path.name} is not a regular file")
    for receipt in receipts:
        if receipt.size_bytes != info.st_size or receipt.filename != path.name:
            problems.append(f"the receipt {receipt.file_name()} describes {receipt.size_bytes:,} "
                            f"bytes named {receipt.filename}, and the file is {info.st_size:,} "
                            f"bytes named {path.name}")
    return StoredSource(role, sha256, path, info.st_size, tuple(receipts),
                        "; ".join(problems) if problems else None)


def list_store(root: Path) -> List[StoredSource]:
    """Every digest directory under `root`, role by role in `SOURCE_ROLES`
    order and by digest within a role, each with its file, its size and its
    receipts, or why it is not usable. Stats and the small receipt reads only:
    nothing is hashed. Hidden entries (`INCOMING` among them) and anything
    that is not a role directory are not listed.

    Raises:
        OSError: `root` cannot be listed.
    """
    root = Path(root)
    out: List[StoredSource] = []
    for role in SOURCE_ROLES:
        directory = root / role
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") or not entry.is_dir():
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
    if role not in SOURCE_ROLES:
        raise SourceRefused(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    if not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
        raise SourceRefused(f"{str(sha256)[:80]!r} is not a SHA-256 digest")
    directory = Path(root) / role / sha256
    if not directory.is_dir():
        raise SourceRefused(f"no {role} file with the digest {sha256[:12]} is kept in {root}")
    entry = _digest_entry(Path(root), role, directory)
    if entry.problem is not None:
        raise SourceRefused(entry.problem)
    if not entry.buildable:
        raise SourceRefused(f"the {role} file {sha256[:12]} has no receipt saying it was "
                            "checked as buildable; Check it first")
    return entry.path


#: What a file kept under a digest's name is when its bytes are not that
#: digest's (`_kept_problem`; review fix DS-R3).
_KEPT_DIFFERS = "does not match its digest"


def _kept_problem(target: Path, receipt: Receipt) -> Optional[str]:
    """Why the entry already at `target`, the name `receipt`'s digest gives
    its file, is not the bytes `receipt` describes, as words a reason goes on
    from, or None when it is: a regular file (never followed through a link)
    of the receipt's size whose bytes hash to the receipt's digest. The size
    is compared first, so a file of another size is never read."""
    try:
        info = target.lstat()
    except OSError as exc:
        return f"cannot be checked ({exc.strerror or type(exc).__name__})"
    if not stat.S_ISREG(info.st_mode):
        return "is not a regular file"
    if info.st_size != receipt.size_bytes:
        return _KEPT_DIFFERS
    try:
        digest = file_sha256(target)
    except OSError as exc:
        return f"cannot be read ({exc.strerror or type(exc).__name__})"
    return _KEPT_DIFFERS if digest != receipt.sha256 else None


def publish(root: Path, role: str, staged: Path, receipt: Receipt) -> StoredSource:
    """Keep the checked file `staged` as `<root>/<role>/<sha256>/<name>` and
    add its receipt. **In this order:**

    1. Place the file without replacing anything (`file_modes.place_new`: a
       hard link, or an exclusive claim then a rename). If a file is already
       there, only a receipt is added, and only when it holds the receipt's
       bytes (`_kept_problem`).
    2. Write the receipt (`write_json_atomic`, `RECEIPT_MODE`) under its own
       name (`Receipt.file_name`): **the commit point** for "usable".
    3. Remove the staged name.

    A crash between 1 and 2 leaves a complete, digest-named file with no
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

    Raises:
        SourceRefused: the receipt is not for this role, or the file kept
            under the same digest is not those bytes (nothing is replaced).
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
    os.makedirs(directory, exist_ok=True)
    target = directory / receipt.filename
    try:
        place_new(staged, target)
    except FileExistsError:
        problem = _kept_problem(target, receipt)
        if problem is not None:
            # Short enough that a page's one-line lead holds it whole.
            raise SourceRefused(
                f"the copy kept as {receipt.sha256[:12]} {problem}; nothing was replaced; "
                "remove it from the source files folder and retry",
                level_reached="buildable") from None
    receipt_path = directory / receipt.file_name()
    if receipt_path.exists():
        raise SourceRefused(f"{receipt_path} is already there; a receipt is never rewritten",
                            level_reached="buildable")
    write_json_atomic(receipt_path, receipt.as_json(), file_mode=RECEIPT_MODE)
    staged.unlink(missing_ok=True)
    return _digest_entry(root, role, directory)
