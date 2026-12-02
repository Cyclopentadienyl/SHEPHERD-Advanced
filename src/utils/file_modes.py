"""
Staging files that publish with a plain open()'s mode
=====================================================
A file written to a temporary name and renamed into place carries the
temporary file's mode, and ``tempfile`` creates every file 0600. Before the
atomic writers arrived (September 2026), the UI config was written with
``open(path, "w")`` and the shortest-path table with ``torch.save(path)``: a
new file got the directory's policy and a rewritten one kept its mode. The
atomic writers turned both into 0600 -- new files, and replacements of files
that had been 0644 -- so a service or a second account reading the workspace
could no longer open them.

``create_staging_file`` restores what a plain ``open()`` does, without reading
the umask:

- **A new target** is staged with ``os.open(..., 0o666)``, so the kernel applies
  the umask, or the directory's default ACL where one exists, exactly as it
  would for ``open()``.
- **An existing target** is staged with that file's permission bits, so an
  operator's 0600 stays 0600 and a group-shared 0640 stays 0640.

What renaming cannot reproduce, and this does not claim to: the replacement
is a new inode, owned by the writing account and its group (or the
directory's group where the directory is setgid), and extended ACL entries on
the old file are not copied. Whether another account can read the published
file also depends on the directories above it being searchable by that account.

What this does not defend against: an account that can rename files in the
directory can still substitute the staged file between the write and the
caller's rename, as it could with ``tempfile``. The mode is set through the
open descriptor, so such an account cannot redirect that; the directories
themselves must not be writable by accounts that are not trusted.

``publish_bytes`` is the whole publish sequence for bytes already in memory --
stage, write, flush, fsync, rename, and remove the staged file on any failure --
returning the digest of exactly the bytes written. ``publish_chunks`` is the
same sequence for bytes produced chunk by chunk (a file too large to hold as
one bytes object), and ``publish_bytes`` is that sequence with one chunk. Each
writer that predates them repeats that sequence itself; they are not migrated
here.

**Publishing without replacing** (``publish_bytes(..., replace=False)``, since
K8-6r.4): the staged file is hard-linked to the target, so the check that
nothing is there and the placement are one step, and the target is never
overwritten. Where the filesystem has no hard links, the target is first
claimed as a new empty file and the staged file then renamed onto that claim;
the limit of that fallback is stated at ``publish_bytes``. That placement is
``place_new``, public since the Datasets round (2026-11-29) for a file a
caller wrote itself: the source store keeps each checked source file with it
(``src.kg.source_store.publish``), so there is one no-clobber placement.

**Publishing a directory without replacing** (``publish_directory``, the
Datasets round, 2026-11-29): a workspace is written whole into a staging
directory beside its target and then renamed to its name in one step that
never replaces anything there, a file, a link, an empty directory or a full
one. On Linux that step is the kernel's ``renameat2(..., RENAME_NOREPLACE)``,
which checks for the name and renames under the parent directory's lock, so
of several publishers of one name exactly one succeeds.

**A folder written for a drive** (2026-12-01, the package format,
`docs/working/packages/SPEC.md` A.5 and B.2): ``fat_name_problem`` is
``plain_name_problem`` plus what FAT and exFAT refuse or fold, so a name
written to a USB stick comes back as itself; ``sync_tree`` puts a written
folder's directories on disk bottom-up, and ``drop_cached`` drops a written
file from the page cache so that a read-back reads the drive, not memory.
Used by the package jobs.

Module: src/utils/file_modes.py
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import logging
import os
import secrets
import stat
import sys
from pathlib import Path
from typing import IO, Any, Iterable, Optional, Tuple

logger = logging.getLogger(__name__)

#: Only permission bits are carried over: a setuid, setgid or sticky bit on a
#: data file is not something a rewrite should reproduce.
_PERMISSION_BITS = 0o777


def _new_file_flags() -> int:
    """The flags of a new file that must not exist yet (``O_EXCL``: not even
    as a dangling link): a staging name (`create_staging_file`) and the claim
    of a target published without replacing (`publish_bytes`,
    ``replace=False``). Read at each call, as the platform states them."""
    return (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL
        | getattr(os, "O_BINARY", 0)      # Windows: no newline translation
        | getattr(os, "O_NOINHERIT", 0)   # Windows: not inherited by children
        | getattr(os, "O_CLOEXEC", 0)
    )


def create_staging_file(
    target: str | os.PathLike[str],
    *,
    binary: bool = True,
    encoding: str | None = None,
    prefix: str | None = None,
    suffix: str = ".tmp",
) -> tuple[IO, str]:
    """Open a new file beside ``target`` for writing; return it and its path.

    The file is created with the mode ``open(target, "w")`` would have left
    ``target`` with (see the module docstring), so renaming it over ``target``
    publishes that mode. The caller writes, closes, and renames it, and removes
    it on failure, as it did with ``tempfile``.

    The name is ``prefix`` (``target``'s name by default), a random part, and
    ``suffix``, created with ``O_EXCL`` so it is never an existing file or a
    symlink planted in its place.
    """
    target = Path(target)
    try:
        existing: int | None = stat.S_IMODE(os.stat(target).st_mode) & _PERMISSION_BITS
    except FileNotFoundError:
        existing = None

    flags = _new_file_flags()
    stem = target.name if prefix is None else prefix
    for _ in range(100):
        path = target.parent / f"{stem}{secrets.token_hex(8)}{suffix}"
        try:
            fd = os.open(path, flags, 0o666 if existing is None else existing)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(
            errno.EEXIST, "no unused staging name after 100 tries", str(target.parent)
        )

    try:
        if existing is not None and hasattr(os, "fchmod"):
            # The umask applies to os.open's mode too, so a 0664 target staged
            # under umask 022 comes out 0644 until this sets the old mode
            # exactly. **Through the descriptor, not the path:** between the
            # O_EXCL create and a chmod by name, an account that can rename
            # files in this directory could swap the name for a symlink, and
            # chmod would follow it to another file. Without fchmod (Windows
            # before Python 3.13) os.open's mode has already set the one bit
            # Windows keeps, the read-only flag.
            os.fchmod(fd, existing)
    except BaseException:
        os.close(fd)
        path.unlink(missing_ok=True)
        raise
    try:
        # fdopen owns the descriptor from here, and closes it if it fails;
        # closing it again could close a number another thread has reused.
        handle = os.fdopen(fd, "wb" if binary else "w", encoding=None if binary else encoding)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return handle, str(path)


def publish_bytes(
    target: str | os.PathLike[str], data: bytes, *, replace: bool = True
) -> str:
    """Write `data` to `target` whole, and return the SHA-256 of exactly those bytes.

    The bytes go to a staging file beside `target` (`create_staging_file`: an
    unused name, the mode ``open()`` would give, an existing target's mode
    kept), are flushed to disk and renamed over `target`. A failure before the
    file is placed (the rename, or with ``replace=False`` the link or the
    replace of the claim) removes the staged file and leaves `target` as it
    was, but for the empty file the ``replace=False`` fallback claims there
    (below), so a reader sees the old file or the new one and never a part of
    either. The placement is the commit point: an `OSError` after it (only
    the removal of the staging name, with ``replace=False``) does not report
    a whole `target` as failed.

    **The digest is of the bytes written, not of the file read back** (the
    writers' rule since contract M3b): a manifest that binds this file can take
    it without a second read, and a file replaced after the rename is not the
    one recorded. `data` must be `bytes`, which cannot change between the hash
    and the write; anything else is refused before a staging file exists.

    **Creates no directories.** A missing parent raises `FileNotFoundError`:
    where a file is published is the caller's decision, and a directory made
    here would be one nobody chose.

    **``replace=True``** (the default, every writer before K8-6r.4):
    ``os.replace`` overwrites an existing target.

    **``replace=False``: an existing target is never overwritten.** The staged
    file is hard-linked to `target` (``os.link``), which fails when anything is
    there, a dangling link included, so the check and the placement are one
    step; the staging name is then removed, and an `OSError` doing so leaves
    that name, a second name for the same bytes, beside the published
    `target` rather than report it as failed. A target that is taken raises
    `FileExistsError` naming `target` only, with the staged file removed and
    `target` as it was. Only that error is a collision: any other error from
    ``os.link`` (on Linux, EPERM where the filesystem has no hard links,
    ENOTSUP or EXDEV) falls back to claiming `target` as a new empty file
    (``O_CREAT | O_EXCL``, which also fails with `FileExistsError` when
    anything, a dangling link included, is there) and then ``os.replace``-ing
    the staged file onto that empty claim, so the bytes still appear whole.
    A failure after the claim leaves the empty claimed file at `target`, never
    removed by name: the caller reports it as a failed publication, and a later
    writer that must not overwrite is refused by it.

    **The limit of that fallback, stated rather than hidden.** Its
    ``os.replace`` is itself an overwriting call. It does not overwrite another
    writer's file only because `target` is still the empty file this same call
    claimed with ``O_CREAT | O_EXCL`` a moment before, and because every
    writer that publishes there follows the same rule (claim first, never
    replace or remove another's claim). It is not safe against a writer that
    does not, or a person, replacing or removing the claimed file between the
    claim and the replace, and no check before the replace is claimed to close
    that window. The error numbers are Linux's; what Windows gives on FAT or
    exFAT is not checked.
    """
    if not isinstance(data, bytes):
        raise TypeError(
            f"publish_bytes takes bytes, got {type(data).__name__}; nothing was written to "
            f"{target}"
        )
    return publish_chunks(target, (data,), replace=replace)[0]


def publish_chunks(
    target: str | os.PathLike[str], chunks: Iterable[bytes], *, replace: bool = True
) -> Tuple[str, int]:
    """Write the bytes `chunks` yields, in order, to `target` whole, and return
    the SHA-256 of exactly those bytes and their length.

    `publish_bytes`' sequence (its docstring states it, ``replace`` included)
    for bytes made one chunk at a time, so a large file is never held as one
    bytes object: each chunk is hashed and written to the staging file as it
    comes, then the whole file is flushed to disk and placed at `target` in one
    step. A failure at any point, a chunk that is not `bytes` or an interrupt
    while the chunks are made among them, removes the staged file and leaves
    `target` as it was (but for the empty claim of the ``replace=False``
    fallback, as there), so a reader never sees part of the file.
    """
    target = Path(target)
    digest = hashlib.sha256()
    size = 0
    handle, staged = create_staging_file(target, binary=True)
    try:
        with handle:
            for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise TypeError(f"publish_chunks takes chunks of bytes, got "
                                    f"{type(chunk).__name__}; nothing was written to {target}")
                digest.update(chunk)
                handle.write(chunk)
                size += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(staged, target)
        else:
            place_new(staged, target)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise
    return digest.hexdigest(), size


def _taken(target: Path) -> FileExistsError:
    """The collision `publish_bytes(replace=False)` raises: `target` only, never
    the staging name beside it."""
    return FileExistsError(errno.EEXIST, "a file is already there and is never replaced",
                           str(target))


def place_new(staged: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """Put the whole, written file `staged` at `target`, which must not exist:
    the no-clobber placement of `publish_bytes(..., replace=False)` (its
    docstring states the rule and the limit of the fallback), for a file a
    caller wrote itself (the source store's publish, `src.kg.source_store`).

    A hard link (``os.link``) is the check that nothing is there and the
    placement in one step, and the staging name is then removed; where the
    filesystem has no hard links, `target` is claimed as a new empty file
    (``O_CREAT | O_EXCL``) and `staged` renamed onto that claim. Either way
    the staging name is gone once this returns.

    Raises:
        FileExistsError: something (a file, a link, a dangling link) is
            already at `target`, naming `target` only; `staged` is left in
            place for the caller, and `target` is as it was.
        OSError: the placement failed otherwise; the caller removes `staged`.
    """
    staged, target = str(staged), Path(target)
    try:
        os.link(staged, target)
    except FileExistsError:
        raise _taken(target) from None
    except OSError:
        # No hard link here (a filesystem without them, or another device):
        # claim the target as a new empty file, then replace that claim.
        try:
            fd = os.open(target, _new_file_flags(), 0o666)
        except FileExistsError:
            raise _taken(target) from None
        os.close(fd)
        os.replace(staged, target)
        return
    # The link is the commit point: `target` holds the whole bytes. Removing the
    # staging name is tidying, and its failure must not report that file as failed.
    try:
        Path(staged).unlink(missing_ok=True)
    except OSError:
        pass


#: ``renameat2``'s "the current directory" descriptor and its no-replace flag
#: (Linux, ``<fcntl.h>`` and ``<linux/fs.h>``).
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
#: The answers of ``renameat2`` that mean "not here" (a filesystem without
#: the flag, NFS for one, or a kernel without the call), after which the
#: fallback runs; any other error is the publish's own failure.
_NO_RENAMEAT2 = (errno.EINVAL, errno.ENOSYS)


def _renameat2() -> Optional[Any]:
    """glibc's ``renameat2`` (2.28 and later) through ctypes, or None where
    this is not Linux or the C library has no such symbol."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        function = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return None
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                         ctypes.c_uint]
    function.restype = ctypes.c_int
    return function


def _taken_directory(target: Path) -> FileExistsError:
    """The collision `publish_directory` raises: `target` only."""
    return FileExistsError(errno.EEXIST, "something is already there and is never replaced",
                           str(target))


def _sync_directory(directory: Path) -> None:
    """fsync `directory`, so the rename that published into it is on disk.
    After the commit point: a failure is logged, never raised, since the
    directory is published whatever this answers."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError as exc:
        logger.warning("%s could not be opened to sync it: %s", directory, exc)
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        logger.warning("%s could not be synced: %s", directory, exc)
    finally:
        os.close(fd)


def _claim_then_rename(staged: Path, target: Path) -> None:
    """The fallback of `publish_directory`: `target` is claimed as a new empty
    directory (``mkdir`` fails when anything is there), then `staged` is
    renamed onto that claim. ``rename(2)`` replaces only an empty directory,
    so content is never overwritten; the cost is a moment in which the empty
    claim is visible. On Windows ``os.rename`` itself refuses an existing
    target."""
    if os.name == "nt":
        try:
            os.rename(staged, target)
        except FileExistsError:
            raise _taken_directory(target) from None
        return
    try:
        os.mkdir(target)
    except FileExistsError:
        raise _taken_directory(target) from None
    try:
        os.rename(staged, target)
    except BaseException:
        # Only this call's own claim, and only while it is still empty:
        # rmdir refuses a directory another writer has put anything in.
        try:
            os.rmdir(target)
        except OSError:
            pass
        raise
    _sync_directory(target.parent)


def publish_directory(staged: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """Rename the whole, written directory `staged` to `target`, **which is
    never replaced**: if anything is at `target` (a file, a link, a dangling
    link, an empty directory or a full one), nothing changes and
    `FileExistsError` names `target`.

    `staged` must be beside `target` (one filesystem), as a build's staging
    is (`src.kg.workspace_build`).

    - **Linux**: ``renameat2(AT_FDCWD, staged, AT_FDCWD, target,
      RENAME_NOREPLACE)``, then an fsync of the parent. The kernel checks for
      the name and renames as one operation under the parent directory's
      lock, so of several concurrent publishers to one name exactly one
      succeeds and every other gets ``EEXIST``. (``os.rename`` silently
      replaces an empty directory; this does not.)
    - **Fallback**, where the symbol is missing or the call answers
      ``EINVAL`` or ``ENOSYS`` (a filesystem without the flag, NFS for one),
      and on other POSIX systems: claim `target` with ``mkdir``, then rename
      onto that empty claim (`_claim_then_rename`). On Windows,
      ``os.rename``, which refuses an existing target.

    Raises:
        FileExistsError: something is at `target`; `staged` is left as it
            was, for the caller to remove.
        OSError: the rename failed otherwise; `staged` is left as it was.
    """
    staged, target = Path(staged), Path(target)
    rename = _renameat2()
    if rename is not None:
        answer = rename(_AT_FDCWD, os.fsencode(staged), _AT_FDCWD, os.fsencode(target),
                        _RENAME_NOREPLACE)
        if answer == 0:
            _sync_directory(target.parent)
            return
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise _taken_directory(target)
        if code not in _NO_RENAMEAT2:
            raise OSError(code, os.strerror(code), str(staged), None, str(target))
    _claim_then_rename(staged, target)


def sync_tree(directory: str | os.PathLike[str]) -> None:
    """fsync every directory of the written folder `directory`, deepest first
    and `directory` last, so the names of what was written there are on disk
    before the folder is published (a package's staging, B.2 of
    `docs/working/packages/SPEC.md`). Files are not synced here: each was
    synced when it was written (`publish_chunks`). Links are not followed.

    A failure, to list a directory or to sync one, is logged and never raised,
    as `publish_directory`'s own sync of the parent is: the files' digests are
    read back afterwards, and that read, not this call, says whether the drive
    kept them. Used by the package jobs."""
    def unlisted(exc: OSError) -> None:
        logger.warning("%s could not be listed to sync it: %s", exc.filename, exc)

    for here, _dirs, _files in os.walk(directory, topdown=False, onerror=unlisted):
        _sync_directory(Path(here))


def drop_cached(path: str | os.PathLike[str]) -> None:
    """Put the written file `path` on disk and drop it from the page cache, so
    that the next read of it reads the drive and not memory (a package's
    read-back, B.2 of `docs/working/packages/SPEC.md`): a failing or
    counterfeit USB stick is caught by that read, not at the hospital.

    The file is opened for reading without following a link, synced
    (``os.fsync``: an error is the drive's and is raised), then
    ``posix_fadvise(..., POSIX_FADV_DONTNEED)`` is asked, best effort: where
    the platform has no such call, or the kernel refuses it, that is logged
    and the read-back reads what it gets. Used by the package jobs."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
        advise = getattr(os, "posix_fadvise", None)
        if advise is None:
            logger.warning("%s stays cached: this platform has no posix_fadvise", path)
            return
        try:
            advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as exc:
            logger.warning("%s stays cached: %s", path, exc)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# A file's name and size, in the words every surface says them
# ---------------------------------------------------------------------------
def plain_name_problem(name: str) -> Optional[str]:
    """**Why `name` is not a plain file name**, or None: one component a
    folder can hold under that name and nothing else, so it can never name a
    place outside the folder, a hidden file or a device. Empty, ``.`` and
    ``..``, a leading dot, a path separator (``/`` or ``\\``), a character
    below 0x20 or 0x7F, more than 255 bytes in UTF-8 are not. The words say
    why without the name; each caller names it its own way. Its caller is
    the drive rule (`fat_name_problem`, the package format). *A22 audit
    (2026-11-30): the browser receiver and the acquisition CLI's ``--name``
    kept a copy each; both were retired with the browser upload on
    2026-12-02.*"""
    if not name:
        return "it is empty"
    if name in (".", "..") or name.startswith("."):
        return "it starts with a dot"
    if any(ch in name for ch in "/\\") or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        return "it holds a path separator or a control character"
    if len(name.encode("utf-8")) > 255:
        return "it is longer than 255 bytes"
    return None


#: The characters FAT and exFAT refuse in a name, beyond a separator and a
#: control character (`plain_name_problem`).
_FAT_REFUSED = '"*:<>?|'
#: The names Windows keeps for a device, whatever follows the first dot and in
#: any case: a file named so on a drive cannot be opened there.
_DOS_DEVICES = frozenset(("con", "prn", "aux", "nul", *(f"com{n}" for n in range(10)),
                          *(f"lpt{n}" for n in range(10))))


def fat_name_problem(name: str) -> Optional[str]:
    """**Why `name` is not a name a FAT or exFAT drive keeps as itself**, or
    None (2026-12-01, the package format, `docs/working/packages/SPEC.md`
    A.5): `plain_name_problem`'s rule, and then any of ``" * : < > ? |``, a
    trailing dot or space (which the drive drops), or a device name (``con``,
    ``prn``, ``aux``, ``nul``, ``com0`` to ``com9``, ``lpt0`` to ``lpt9``)
    before the first dot, in any case. The words say why without the name, as
    `plain_name_problem`'s do. Every name a package holds passes it (the
    package jobs, `src.kg.package_format`)."""
    problem = plain_name_problem(name)
    if problem is not None:
        return problem
    if any(ch in _FAT_REFUSED for ch in name):
        return 'it holds a character a drive cannot hold (" * : < > ? |)'
    if name.endswith((".", " ")):
        return "it ends in a dot or a space"
    if name.split(".", 1)[0].lower() in _DOS_DEVICES:
        return "it is a name a drive keeps for a device"
    return None


#: **The decimal units every size is said in** (the Datasets round's §4.2: MB = 10**6
#: bytes), largest first.
SIZE_UNITS = (("GB", 10 ** 9), ("MB", 10 ** 6), ("kB", 10 ** 3))


def size_words(size: Any) -> Optional[str]:
    """**A file's size in decimal units**, as every size limit and file is said (MB =
    10**6 bytes, the Datasets round's §4.2, so the words beside a limit are exact):
    "1.2 MB", "640 kB", "12 bytes", "1.3 GB"; None for no size. One decimal under 100
    units, none from 100, **rounded half up on the exact count** (whole numbers only, so a
    script that says a size, as the retired browser control did until 2026-12-02, can say
    the same words for the same size). **The one rule**: the GUI
    (`src.webui.components.renderers.size_words`)
    and a download's or a copy's refusal (`src.kg.acquire`) say a limit alike. *A22 audit
    (2026-11-30): the refusal had its own rule, "250.0 MB" beside the page's "250 MB".*"""
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return None
    for unit, scale in SIZE_UNITS:
        if size >= scale:
            if size < 100 * scale:
                whole, tenth = divmod((size * 10 + scale // 2) // scale, 10)
                return f"{whole}.{tenth} {unit}" if tenth else f"{whole} {unit}"
            return f"{(size + scale // 2) // scale} {unit}"
    return f"{size} byte{'' if size == 1 else 's'}"


__all__ = ["SIZE_UNITS", "create_staging_file", "drop_cached", "fat_name_problem", "place_new",
           "plain_name_problem", "publish_bytes", "publish_chunks", "publish_directory",
           "size_words", "sync_tree"]
