"""
A read of the saved settings file that the system refuses, for tests (BACKLOG 120)
=================================================================================
Codex's review of 2026-12-19 (CHECKS §1, "設定讀取與快取") and the probe of
`db264a3a` (N4, O1): one EMFILE or EIO at a read of the saved settings file
turned into a problem quoting the system's text, and that problem was cached by
the file's identity, so every later request failed until the file changed or
the service restarted, while reading the same file again worked.

- `RefusedReads(monkeypatch, path, code, marker)`: while it is armed, a read of
  `path` (`Path.read_bytes`, the one the settings file is read with) raises
  ``OSError(code, marker)``, so the marker stands where the system's text would
  (its ``strerror``): no problem, refusal, status or page may say it, and the
  service log must. Every other read is the real one. `hits` counts the reads
  it refused; with `shots`, it disarms itself after that many (a fault that
  clears within one view: BACKLOG 120, fix round 1, F3); with `skip`, the first
  that many reads while armed are real (a fault that begins after a writer's own
  read under the file's lock: BACKLOG 120, fix round 2, G3).
- `CLASSES`: the errnos a test covers and their class, as
  `src.config.system_refusals` names it.
- `NoFreeDescriptors()`: a real exhaustion (POSIX), the process's soft
  ``RLIMIT_NOFILE`` lowered and every descriptor below it filled, given back on
  exit (the probe of `db264a3a`'s harness).
- `rewrite(path)`: the same content under a new inode, as Settings' Save and
  Apply write it (``os.replace``), so the settings cache keyed by the file's
  identity is cold.
- `identity(path)`: what the cache keys the file by, with its bytes, to show a
  recovery changed nothing.

Module: tests/fixtures/refused_reads.py
"""
from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

#: Each errno a test injects, by name, and its class (`system_refusals.cause_class`).
CLASSES = {
    "EMFILE": "too_many_open_files",
    "ENFILE": "too_many_open_files",
    "EIO": "other",
    "EACCES": "permission",
    "EPERM": "permission",
}


class RefusedReads:
    """`Path.read_bytes` of one file refused with ``OSError(code, marker)``
    while `armed` (see the module docstring)."""

    def __init__(self, monkeypatch: Any, path: Path, code: int, marker: str,
                 armed: bool = True, shots: int | None = None, skip: int = 0) -> None:
        self.path = Path(path)
        self.code = code
        self.marker = marker
        self.armed = armed
        self.shots = shots
        self.skip = skip
        self.hits = 0
        real = Path.read_bytes

        def read_bytes(file: Path) -> bytes:
            if self.armed and Path(file) == self.path:
                if self.skip > 0:
                    self.skip -= 1
                    return real(file)
                self.hits += 1
                if self.shots is not None and self.hits >= self.shots:
                    self.armed = False
                raise OSError(self.code, self.marker)
            return real(file)

        monkeypatch.setattr(Path, "read_bytes", read_bytes)


def rewrite(path: Path) -> None:
    """`path`'s content again under a new inode (``os.replace``), as Settings
    writes it: the settings cache, keyed by the file's identity, is cold."""
    path = Path(path)
    fresh = path.with_name(path.name + ".rewrite")
    fresh.write_bytes(path.read_bytes())
    os.replace(fresh, path)


def identity(path: Path) -> tuple[Any, ...]:
    """The file's identity as the cache keys it, and its bytes."""
    info = os.stat(path)
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            Path(path).read_bytes())


class NoFreeDescriptors:
    """No descriptor free while inside: the soft ``RLIMIT_NOFILE`` lowered to a
    little above the highest descriptor open, and every one below it filled.
    POSIX only; the limit and the descriptors are given back on exit."""

    def __enter__(self) -> NoFreeDescriptors:
        import resource

        self.limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        used = [int(name) for name in os.listdir("/proc/self/fd")] if Path(
            "/proc/self/fd").is_dir() else [255]
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(used) + 64, self.limits[1]))
        self.filled = []
        try:
            while True:
                self.filled.append(os.open(os.devnull, os.O_RDONLY))
        except OSError as exc:
            if exc.errno != errno.EMFILE:
                self.__exit__()
                raise
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        import resource

        for fd in self.filled:
            try:
                os.close(fd)
            except OSError:
                pass
        self.filled = []
        resource.setrlimit(resource.RLIMIT_NOFILE, self.limits)
        return False
