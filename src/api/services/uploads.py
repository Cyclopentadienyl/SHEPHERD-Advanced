"""
Files sent from a browser: the one receiver
===========================================
The Datasets round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.3). A
file chosen on "This computer" (a source role's file in Datasets › Sources, a
case file in Datasets › Evaluation data) is sent by the page to ``POST
/api/v1/uploads/{kind}`` (`src.api.routes.uploads`), and received here. **An
upload only stages a file** and answers its id: it starts no job and checks
nothing of its content. A role's file is checked by the next **Get**
(`source_acquisition.start`, which claims it by id through `claim_upload`; it
named `resolve_upload` here until 2026-12-01, JS-6), a case file by the import
flow's Preview (`evaluation_import`).

**Checks before the body is read, in this order** (`_admit`; D8 is the
route's dependency, before this module is called):

1. the kind, one of `UPLOAD_KINDS` (the four source roles and ``cases``);
2. the name, by the plain-name rule (`_name_problem`): one component, not
   ``.``/``..``, no leading dot, no ``/``, ``\\``, NUL or control character, at
   most 255 UTF-8 bytes;
3. the destination folder set and usable: the source files folder for a role
   (`server_settings.sources_directory`), the results registry for a case
   file (`server_settings.cohort_registry`). It is **captured** here: the
   upload is registered as open under it (in this process, until it ends),
   and its id is bound to it;
4. ``Content-Length`` present, and at most the kind's limit (`UPLOAD_LIMITS`);
5. the folder's free space at least the length plus `_SPACE_MARGIN`.

A refusal reads nothing of the body and writes nothing. The data slot is not
asked: staging a file needs no job.

**The body is streamed** (`_stream`) into a server-named file created with
``O_EXCL`` inside ``<folder>/.incoming/``: ``up-<id>.part``, renamed to
``up-<id>`` for a role; for a case file ``up-<id>/.part`` in a server-named
directory, renamed to ``up-<id>/<name>`` inside it, so the import records the
user's file name as its source's (G3). **The user's name never names anything
else on the server.** Each chunk is written, and hashed as it passes, in a
worker thread (`fingerprint.DigestingFile`). The transfer is stopped, and only
its own file removed, when more bytes arrive than ``Content-Length`` said, the
stream ends short of it (the browser left: a refresh or a closed tab), no
chunk arrives for `IDLE_SECONDS`, the disk fills, or anything else fails or
cancels it.

**A sent file is used by its id** (`resolve_upload`), which re-reads the
folder of its kind and refuses an upload whose bound folder is no longer that
folder ("The source files folder changed after this file was sent. Send it
again."), discarding it: that keeps an Apply that crossed the upload correct.
An Apply of the folder an upload streams into waits while it is open
(`open_upload_reason`, the ``"uploads"`` gate of `settings_store.APPLY_GATES`,
answered by `src.api.services.data_locations`), so a long upload is not
wasted; the binding covers the moment the two cross. **An import writing a
version into the results registry is registered here the same way**
(`importing`; the review of `88bbccd`, JS-1, 2026-12-01): an Apply of the
registry waits while it writes ("a version is being imported into the results
registry"), so it is never answered applied while the version lands in the
registry it replaced. A role's file is then
taken into a job's staging by **Get** (`source_acquisition.start`: a second
name in the job's own ``.incoming/<job_id>/``, then this one removed); a case
file is removed after its Import, when the import form's source changes or
the form closes (`discard_upload`).

**A Get claims the file it takes** (`claim_upload`, then `release_upload`; the
review of `88bbccd`, BACKLOG 79 (b), 2026-12-01): under this receiver's lock,
the same lock a discard takes, so a discard that comes while the Get starts
its job (the page replacing the file its role held with another one sent
meanwhile, or letting it go) leaves it to the job, and the sweep leaves it
too. When the start ends the claim does: the job started, and this name goes
(the job keeps its own); it did not, and the file stays held for the page,
or goes if the page let it go meanwhile. Until then a discard landing between
the Get's resolution and its link removed the file, and the job could not be
given it. A discard that lands before the claim, after the Get read its
choices, still removes the file (the page reads a Get's batch and the Get
claims it in two steps); that Get is refused in its own words, that the page
replaced or removed the file (`_LET_GO_WORDS`; the review of `88bbccd`, JS-3,
2026-12-01), never that no file was sent. **A sent file never used is removed by
`sweep_uploads` after a day**, run at each upload on the folder it receives
into; it removes only this receiver's own ``.incoming/up-*`` entries, never a
job's staging (a job's hard link to a sent file keeps its bytes) and never a
user's file.

**What the process keeps** is an id's binding (its kind, its name, its folder,
its file, its size and digest), in memory: the page that sent a file holds its
id in its session, which a restart of the service ends too. A file sent before
a restart is no longer known by its id, and the sweep removes it after a day.

Module: src/api/services/uploads.py
"""
from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import shutil
import stat
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, NamedTuple, Optional, Tuple

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request

from src.config import server_settings
from src.config.deployment_settings import KEY_REGISTRY, KEY_SOURCES_DIR
from src.config.kg_sources import ROLE_NAMES, SOURCE_ROLES
from src.kg import source_store
from src.utils.file_modes import plain_name_problem
from src.utils.fingerprint import DigestingFile

logger = logging.getLogger(__name__)

__all__ = [
    "CASES",
    "StagedUpload",
    "UPLOAD_KINDS",
    "UPLOAD_LIMITS",
    "UploadRefused",
    "claim_upload",
    "discard_upload",
    "importing",
    "open_upload_reason",
    "receive_upload",
    "release_upload",
    "resolve_upload",
    "sweep_uploads",
]

#: The kind of a case file (a ``shepherd-cases/1`` source for the import flow).
CASES = "cases"
#: What may be sent: a file of each source role, and a case file.
UPLOAD_KINDS: Tuple[str, ...] = SOURCE_ROLES + (CASES,)
#: The most a sent file of each kind may be, in bytes (decimal, §4.2): a source
#: role's file as the source store bounds it, a case file 64 MB (§6 question 3).
#: The page says it beside "Choose a file…" before a file is chosen.
UPLOAD_LIMITS: Dict[str, int] = {**source_store.SIZE_LIMITS, CASES: 64 * source_store.MB}
#: The free space a folder keeps beyond a file sent into it.
_SPACE_MARGIN = 512 * source_store.MB
#: How long a transfer may wait for its next chunk before it is stopped.
IDLE_SECONDS = 60.0
#: How old an unused sent file is when the sweep removes it (§4.2: a day).
SWEEP_AFTER_SECONDS = 86400.0
#: Where a folder's sent files are staged, beside its own contents (the
#: registry's ``versions/`` and the source store's role directories never list it).
INCOMING = ".incoming"
#: An upload id: the only names this receiver gives (`_entry_id` reads them back).
_ID = re.compile(r"up-[0-9a-f]{32}")
#: This receiver's own entries in ``.incoming``: a file or a directory named by an
#: id, or a file being received (``.part``).
_ENTRY = re.compile(r"(up-[0-9a-f]{32})(\.part)?")
#: The part file of a case upload, inside its server-named directory: never the
#: user's name, which a leading dot can never be (`_name_problem`).
_CASE_PART = ".part"
#: How much of a refused value a refusal repeats.
_ECHO = 80


class UploadRefused(Exception):
    """A file not received, or a sent file that cannot be used, in words for
    the operator (`words`) and the HTTP status the route answers (`status`).
    Nothing was kept of a refused transfer."""

    def __init__(self, words: str, status: int = 400) -> None:
        super().__init__(words)
        self.words = words
        self.status = status


class StagedUpload(NamedTuple):
    """A file received whole: its id, its kind, the name it was sent under, the
    folder it was received into (bound to it), where it is, its size and the
    SHA-256 of its bytes as they were written."""

    upload_id: str
    kind: str
    name: str
    root: Path
    path: Path
    size_bytes: int
    sha256: str


class _Admitted(NamedTuple):
    """An upload that passed every check before its body: its id, kind and
    name, the folder captured for it, its declared length, and where its bytes
    go (`part`, renamed to `final` once whole; `own` is the one entry of
    ``.incoming`` that is this upload's)."""

    upload_id: str
    kind: str
    name: str
    root: Path
    length: int
    own: Path
    part: Path
    final: Path


#: What this process keeps (module docstring), guarded by `_lock`: the uploads
#: being received, by id, with the folder each was captured under, and the
#: imports writing into the registry, each under a key of its own (`importing`);
#: the files received whole and not used yet, by id; those a starting Get has
#: claimed (`claim_upload`), by id, each with whether it is to go when the claim
#: ends without its job (`_HELD`, `_LET_GO`, `_GONE`); and the ids of role files
#: the page let go, the last `_LET_GO_KEPT` (`discard_upload`).
_lock = threading.Lock()
_open: Dict[str, Tuple[str, Path]] = {}
_sent: Dict[str, StagedUpload] = {}
_claimed: Dict[str, str] = {}
_let_go: OrderedDict[str, str] = OrderedDict()
#: A claimed file's state: held for the page; let go by the page (a discard);
#: to go for the receiver's own reason (its folder changed, or its file is gone).
_HELD, _LET_GO, _GONE = "held", "let go", "gone"
#: How many let-go ids the receiver remembers, for `_LET_GO_WORDS`.
_LET_GO_KEPT = 256
#: The kind an import writing into the registry is registered under (`importing`).
_IMPORTING = "import"
#: The refusal of an id no file waits under (used, removed, or sent before a restart).
_NO_FILE = ("No sent file waits under that id: it was used, removed after a day, or sent "
            "before the service restarted. Send the file again.")
#: **The refusal of a Get whose role file the page replaced or removed after the
#: Get read its choices** (`claim_upload`; the review of `88bbccd`, JS-3,
#: 2026-12-01): the role then holds the page's new choice, so the next step is
#: Get again, not a new send.
_LET_GO_WORDS = ("The file sent for {role} was replaced or removed on the page after Get "
                 "read its choices. Press Get again. Nothing was started.")


def _echo(value: Any) -> str:
    text = str(value)
    return repr(text[:_ECHO] + ("…" if len(text) > _ECHO else ""))


def _folder_words(kind: str) -> str:
    """The folder a kind is received into, as a sentence names it."""
    return server_settings.FIELD_NAMES[KEY_REGISTRY if kind == CASES else KEY_SOURCES_DIR]


def _cap(words: str) -> str:
    return f"{words[:1].upper()}{words[1:]}"


def _folder(kind: str, environ: Optional[Mapping[str, str]] = None) -> server_settings.Setting:
    """The setting of the folder `kind` is received into, read now."""
    if kind == CASES:
        return server_settings.cohort_registry(environ)
    return server_settings.sources_directory(environ)


def _name_problem(name: Any) -> Optional[str]:
    """Why `name` is not a plain file name (module docstring, rule 2; the one
    rule, `file_modes.plain_name_problem`), or None."""
    if not isinstance(name, str) or not name:
        return "Name the file: the request gives no file name"
    why = plain_name_problem(name)
    return f"{_echo(name)} is not a plain file name: {why}" if why else None


def _admit(kind: Any, name: Any, length_header: Optional[str],
           environ: Optional[Mapping[str, str]] = None) -> _Admitted:
    """**The checks before the body** (module docstring, 1 to 5), in order;
    the folder captured and the upload registered as open under it (step 3),
    released again by a later refusal. Synchronous, so nothing runs between
    the registration and the caller's ``try`` that ends it.

    Raises:
        UploadRefused: 400 for the kind or the name (and an empty file), 409
            for a folder not set or not usable, 411 for no length, 413 over the
            kind's limit, 507 for too little free space.
    """
    if kind not in UPLOAD_KINDS:
        raise UploadRefused(f"{_echo(kind)} is not a kind of file this server receives "
                            f"({', '.join(UPLOAD_KINDS)}). Nothing was written.", 400)
    problem = _name_problem(name)
    if problem:
        raise UploadRefused(f"{problem}. Nothing was written.", 400)
    setting = _folder(kind, environ)
    if not setting.available:
        # The setting's own words, its trailing "Ref:" line kept last.
        words, ref = (setting.problem.split(" Ref: ", 1) + [""])[:2]
        raise UploadRefused(f"{words.rstrip().rstrip('.')}. Nothing was written."
                            + (f" Ref: {ref}" if ref else ""), 409)
    root = Path(setting.value)
    upload_id = f"up-{uuid.uuid4().hex}"
    with _lock:
        _open[upload_id] = (kind, root)
    try:
        if length_header is None or not length_header.isdigit():
            raise UploadRefused("The request does not say its length (Content-Length), and a "
                                "file is received only with it. Nothing was written.", 411)
        length = int(length_header)
        limit = UPLOAD_LIMITS[kind]
        if length > limit:
            raise UploadRefused(f"{name} is {_bytes(length)}, over the {_bytes(limit)} a file "
                                "of this kind may be. Nothing was written.", 413)
        if length == 0:
            raise UploadRefused(f"{name} is empty. Nothing was written.", 400)
        try:
            free = shutil.disk_usage(root).free
        except OSError as exc:
            raise UploadRefused(f"The free space of {_folder_words(kind)} cannot be read "
                                f"({exc.strerror or type(exc).__name__}). Nothing was "
                                "written.", 507) from None
        if free < length + _SPACE_MARGIN:
            raise UploadRefused(f"{_cap(_folder_words(kind))} has {_bytes(free)} free, too "
                                f"little for {_bytes(length)} with {_bytes(_SPACE_MARGIN)} to "
                                "spare. Nothing was written.", 507)
    except BaseException:
        _end(upload_id)
        raise
    incoming = root / INCOMING
    if kind == CASES:
        own = incoming / upload_id
        part, final = own / _CASE_PART, own / name
    else:
        own = incoming / upload_id
        part, final = incoming / f"{upload_id}.part", own
    return _Admitted(upload_id, kind, name, root, length, own, part, final)


def _bytes(size: int) -> str:
    """A size in the server's refusals: exact bytes (the page says its own sizes in
    decimal units, `renderers.size_words`, and checks a file's size before sending it)."""
    return f"{size:,} byte{'' if size == 1 else 's'}"


def _end(upload_id: str) -> None:
    """The upload no longer open (received, refused or stopped)."""
    with _lock:
        _open.pop(upload_id, None)


def _remove_own(admitted: _Admitted) -> None:
    """Remove what a stopped transfer left: its part file and, for a case file,
    its server-named directory; nothing else."""
    for path in (admitted.part, admitted.final):
        try:
            if path.is_symlink() or path.is_file():
                path.unlink()
        except OSError:
            pass
    if admitted.kind == CASES:
        try:
            admitted.own.rmdir()
        except OSError:
            pass


def _create(admitted: _Admitted) -> Any:
    """The part file, new (``O_EXCL``), readable by this account only, in the
    upload's own place under ``.incoming``; the sweep of that folder first."""
    incoming = admitted.root / INCOMING
    incoming.mkdir(exist_ok=True)
    if not stat.S_ISDIR(incoming.lstat().st_mode):
        # A link in its place would take the file elsewhere.
        raise OSError(errno.ENOTDIR, f"{INCOMING} in {_folder_words(admitted.kind)} is not a "
                                     "directory of its own")
    sweep_uploads(admitted.root)
    if admitted.kind == CASES:
        admitted.own.mkdir(mode=0o700)
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
             | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NOFOLLOW", 0))
    fd = os.open(admitted.part, flags, 0o600)
    return os.fdopen(fd, "wb")


def _seal(handle: Any, admitted: _Admitted) -> None:
    """The whole file on disk under its final name."""
    handle.flush()
    os.fsync(handle.fileno())
    handle.close()
    os.rename(admitted.part, admitted.final)


async def _stream(request: Request, admitted: _Admitted) -> StagedUpload:
    """**The body into the upload's own file** (module docstring), counted
    against its declared length, each chunk written and hashed in a worker
    thread. Anything that stops it removes that file only."""
    handle = None
    try:
        handle = await run_in_threadpool(_create, admitted)
        sink = DigestingFile(handle)
        received = 0
        chunks = request.stream().__aiter__()
        while True:
            try:
                async with asyncio.timeout(IDLE_SECONDS):
                    chunk = await chunks.__anext__()
            except StopAsyncIteration:
                break
            except TimeoutError:
                raise UploadRefused(f"No bytes of {admitted.name} arrived for "
                                    f"{IDLE_SECONDS:.0f} seconds, so the transfer was stopped. "
                                    "Nothing was kept.", 408) from None
            if not chunk:
                continue
            received += len(chunk)
            if received > admitted.length:
                raise UploadRefused(f"More bytes of {admitted.name} arrived than its length "
                                    "said, so the transfer was stopped. Nothing was kept.", 413)
            await run_in_threadpool(sink.write, chunk)
        if received < admitted.length:
            raise UploadRefused(f"The transfer of {admitted.name} ended after "
                                f"{_bytes(received)} of {_bytes(admitted.length)}. Nothing was "
                                "kept.", 400)
        await run_in_threadpool(_seal, handle, admitted)
        handle = None
    except ClientDisconnect:
        raise UploadRefused(f"The browser stopped sending {admitted.name} (the page was "
                            "closed or refreshed). Nothing was kept.", 400) from None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise UploadRefused(f"{_cap(_folder_words(admitted.kind))} filled up while "
                                f"{admitted.name} was received. Nothing was kept.", 507) from None
        logger.warning("A sent file could not be written into %s: %s", admitted.root, exc)
        raise UploadRefused(f"{admitted.name} could not be written "
                            f"({exc.strerror or type(exc).__name__}). Nothing was kept.",
                            500) from None
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
    return StagedUpload(admitted.upload_id, admitted.kind, admitted.name, admitted.root,
                        admitted.final, received, sink.sha256)


async def receive_upload(request: Request, kind: str, name: Any) -> StagedUpload:
    """**Receive one file** (module docstring): the checks before its body
    (`_admit`), then its bytes (`_stream`), kept under its id until used.

    Raises:
        UploadRefused: a check refused it, or the transfer was stopped; its
            status is the route's answer. Nothing of it is kept.
    """
    admitted = _admit(kind, name, request.headers.get("content-length"))
    try:
        staged = await _stream(request, admitted)
    except BaseException:
        _remove_own(admitted)  # at once, never awaited: a cancelled request still tidies
        raise
    finally:
        _end(admitted.upload_id)
    with _lock:
        _sent[staged.upload_id] = staged
    return staged


def _forget(upload_id: str) -> Optional[StagedUpload]:
    with _lock:
        return _sent.pop(upload_id, None)


def _remove_entry(entry: Path) -> bool:
    """Remove one of this receiver's own ``.incoming`` entries: a file, a link
    (never followed) or a directory; whether it is gone."""
    try:
        mode = entry.lstat().st_mode
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        if stat.S_ISDIR(mode):
            shutil.rmtree(entry)
        else:
            entry.unlink()
    except FileNotFoundError:
        return True
    except OSError as exc:
        logger.warning("A sent file could not be removed (%s): %s", entry.name, exc)
        return False
    return True


def resolve_upload(kind: str, upload_id: Any,
                   environ: Optional[Mapping[str, str]] = None) -> StagedUpload:
    """**A sent file, to be used**: the one received under `upload_id` as a
    file of `kind`, still in the folder its kind is received into now. A file
    sent into a folder that is no longer that one is discarded and refused
    (module docstring).

    Raises:
        UploadRefused: the id names no file of `kind` this process received
            (used, removed, or sent before a restart), the file is still being
            received, its folder changed since, or its file is gone.
    """
    with _lock:
        staged = _waiting_locked(kind, upload_id)
    return _usable(kind, staged, environ)


def _waiting_locked(kind: str, upload_id: Any) -> StagedUpload:
    """The file received under `upload_id` as one of `kind`, not being sent
    any more (`resolve_upload`'s first checks). Called under `_lock`."""
    if not isinstance(upload_id, str) or not _ID.fullmatch(upload_id):
        raise UploadRefused(f"{_echo(upload_id)} is not the id of a sent file. Send the file "
                            "again.", 400)
    if upload_id in _open:
        raise UploadRefused("That file is still being sent. Wait until it is sent.", 409)
    staged = _sent.get(upload_id)
    if staged is None or staged.kind != kind:
        raise UploadRefused(_NO_FILE, 404)
    return staged


def _usable(kind: str, staged: StagedUpload,
            environ: Optional[Mapping[str, str]] = None) -> StagedUpload:
    """`staged`, still in the folder its kind is received into now and still a
    regular file (`resolve_upload`'s last checks); discarded and refused
    otherwise."""
    folder = _folder(kind, environ)
    if not folder.available or Path(folder.value) != staged.root:
        _discard(kind, staged.upload_id, _GONE)
        raise UploadRefused(f"{_cap(_folder_words(kind))} changed after this file was sent. "
                            "Send it again.", 409)
    try:
        regular = stat.S_ISREG(staged.path.lstat().st_mode)
    except OSError:
        regular = False
    if not regular:
        _discard(kind, staged.upload_id, _GONE)
        raise UploadRefused(f"{staged.name} is no longer on the server. Send it again.", 410)
    return staged


def claim_upload(kind: str, upload_id: Any,
                 environ: Optional[Mapping[str, str]] = None) -> StagedUpload:
    """**A sent file taken by a starting Get** (module docstring): the file
    `resolve_upload` would give, claimed under this receiver's lock, so a
    discard from now on (`discard_upload`: the page replaced the file or let
    it go) leaves it where it is, and so does the sweep, until the Get's start
    ends (`release_upload`, which every claim is given, whatever happens).

    Raises:
        UploadRefused: as `resolve_upload` does (nothing is claimed then), the
            page replaced or removed the role's file after the Get read its
            choices (409, `_LET_GO_WORDS`), or the file is claimed by another
            start already (409).
    """
    with _lock:
        if isinstance(upload_id, str) and _let_go.get(upload_id) == kind:
            raise UploadRefused(_LET_GO_WORDS.format(role=ROLE_NAMES.get(kind, kind)), 409)
        staged = _waiting_locked(kind, upload_id)
        if upload_id in _claimed:
            raise UploadRefused("That file is being taken by another Get. Wait for it to start "
                                "or end.", 409)
        _claimed[upload_id] = _HELD
    try:
        return _usable(kind, staged, environ)
    except BaseException:
        release_upload(upload_id, taken=False)
        raise


def release_upload(upload_id: Any, *, taken: bool) -> None:
    """**The end of a Get's claim** (`claim_upload`): `taken`, its job
    started and holds its own name of the file, so this one is removed and the
    id forgotten; not taken, the file stays held for the page, unless the page
    let it go while it was claimed, when it is removed now. An id not claimed:
    nothing."""
    with _lock:
        state = _claimed.pop(upload_id, None) if isinstance(upload_id, str) else None
        if state is None:
            return
        staged = _sent.pop(upload_id, None) if (taken or state != _HELD) else None
        if staged is not None and not taken and state == _LET_GO:
            _remember_let_go_locked(staged)
    if staged is not None:
        _remove_entry(staged.root / INCOMING / staged.upload_id)


def discard_upload(kind: str, upload_id: Any) -> None:
    """**A sent file no longer wanted**, removed with its id: after its case
    file's Import, when the import form's source changes or it closes, when a
    role's file is replaced by another or let go. A file of another kind, an
    id not known, or a file already gone: nothing. **A file a starting Get has
    claimed is left to it** (`claim_upload`): marked let go, and removed when
    the claim ends without its job (`release_upload`). A role's file removed
    here is remembered as let go, so a Get that read it before is told so
    (`_LET_GO_WORDS`)."""
    _discard(kind, upload_id, _LET_GO)


def _discard(kind: str, upload_id: Any, why: str) -> None:
    """`discard_upload`'s work: `why` is `_LET_GO` (the page's) or `_GONE` (the
    receiver's own: its folder changed, or its file is gone, `_usable`)."""
    with _lock:
        staged = _sent.get(upload_id) if isinstance(upload_id, str) else None
        if staged is None or staged.kind != kind:
            return
        if upload_id in _claimed:
            _claimed[upload_id] = why
            return
        del _sent[upload_id]
        if why == _LET_GO:
            _remember_let_go_locked(staged)
    _remove_entry(staged.root / INCOMING / staged.upload_id)


def _remember_let_go_locked(staged: StagedUpload) -> None:
    """A role's file the page let go, remembered by its id (the last
    `_LET_GO_KEPT`); a case file is not (its words name a use already). Called
    under `_lock`."""
    if staged.kind not in SOURCE_ROLES:
        return
    _let_go[staged.upload_id] = staged.kind
    while len(_let_go) > _LET_GO_KEPT:
        _let_go.popitem(last=False)


def sweep_uploads(root: Path, *, older_than_seconds: float = SWEEP_AFTER_SECONDS) -> int:
    """**Remove the sent files of `root` left unused** for `older_than_seconds`
    (by the time each was last written): this receiver's own entries of
    ``<root>/.incoming`` only (``up-<id>``, ``up-<id>.part``, a case file's
    ``up-<id>/``), never one being received or claimed by a starting Get
    (`claim_upload`), never a job's staging or anything else there. Returns
    how many were removed; one that cannot be removed is left, and logged."""
    incoming = Path(root) / INCOMING
    try:
        entries = list(incoming.iterdir())
    except OSError:
        return 0
    cutoff = time.time() - older_than_seconds
    with _lock:
        receiving = set(_open) | set(_claimed)
    removed = 0
    for entry in entries:
        match = _ENTRY.fullmatch(entry.name)
        if match is None or match.group(1) in receiving:
            continue
        try:
            written = entry.lstat().st_mtime
        except OSError:
            continue
        if written >= cutoff:
            continue
        if _remove_entry(entry):
            removed += 1
            _forget(match.group(1))
    return removed


def open_upload_reason(root: Path) -> Optional[str]:
    """**Why an Apply of `root` waits now**: a file is being sent into it, or
    a version imported into it (`importing`; a clause, in Apply's words), or
    None. The ``"uploads"`` gate's answer (`data_locations`,
    `settings_store.APPLY_GATES`)."""
    root = Path(root)
    with _lock:
        kinds = [kind for kind, where in _open.values() if where == root]
    if not kinds:
        return None
    if kinds[0] == _IMPORTING:
        return f"a version is being imported into {_folder_words(CASES)}"
    return f"a file is being sent from a browser into {_folder_words(kinds[0])}"


@contextmanager
def importing(environ: Optional[Mapping[str, str]] = None) -> Iterator[None]:
    """**An import writing a version into the results registry, registered
    here as a send into it is** (module docstring; the review of `88bbccd`,
    JS-1, 2026-12-01): while the block runs, an Apply of the registry (and,
    as for a send, of the source files folder: the ``"uploads"`` gate names no
    folder) waits, saying so (`open_upload_reason`). The registry is the one
    a case file is received into, as read now: inside the import's one reading
    of the saved settings, the one it writes into. The import then asks the
    job runner, under the lock every Apply writes under, whether that reading
    is still in effect (`TrainingManager.reading_refusal`), so an Apply either
    came first, and the import is resolved again, or waits for it. No registry
    set: nothing is registered (the import is refused for it anyway)."""
    folder = _folder(CASES, environ)
    if not folder.available:
        yield
        return
    key = f"{_IMPORTING}-{uuid.uuid4().hex}"
    with _lock:
        _open[key] = (_IMPORTING, Path(folder.value))
    try:
        yield
    finally:
        with _lock:
            _open.pop(key, None)
