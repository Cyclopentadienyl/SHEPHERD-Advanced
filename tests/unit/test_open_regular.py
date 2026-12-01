"""
`fingerprint.open_regular`: a regular file, opened without blocking, and nothing else.
=====================================================================================
`docs/working/packages/SPEC.md` A.6 and G.1 (2026-12-01). The package jobs open every
member of a package, from a drive nobody here wrote, through this one opener. A link
as its last part, a linked folder leading out of the package, a FIFO, a socket, a
device or a directory are refused at the open, and a FIFO without waiting for a
writer. A hard link is a regular file and is opened: every caller compares its bytes
with a digest it already holds.

Module: tests/unit/test_open_regular.py
"""
from __future__ import annotations

import errno
import fcntl
import os
import socket
import threading
from pathlib import Path

import pytest

from src.utils.fingerprint import NotRegularFile, ReadOutside, open_regular


@pytest.fixture
def folder(tmp_path) -> Path:
    root = (tmp_path / "pkg").resolve()
    (root / "workspace").mkdir(parents=True)
    (root / "workspace" / "kg.json").write_bytes(b"the graph\n")
    return root


def _opened(path, **kwargs) -> bytes:
    with open_regular(path, **kwargs) as handle:
        return handle.read()


def _fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _within_two_seconds(call):
    box = {}

    def run():
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(2.0)
    assert not worker.is_alive(), "the open blocked"
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_a_regular_file_is_opened_for_blocking_reads(folder):
    with open_regular(folder / "workspace" / "kg.json", within=folder) as handle:
        assert handle.read() == b"the graph\n"
        assert not fcntl.fcntl(handle.fileno(), fcntl.F_GETFL) & os.O_NONBLOCK
        assert not os.get_inheritable(handle.fileno())


@pytest.mark.parametrize("target", ["inside", "outside"])
def test_a_final_link_is_refused(folder, tmp_path, target):
    real = folder / "workspace" / "real.json" if target == "inside" else tmp_path / "real.json"
    real.write_bytes(b"linked bytes\n")
    link = folder / "workspace" / "link.json"
    link.symlink_to(real)
    before = _fds()
    with pytest.raises(OSError) as caught:
        open_regular(link, within=folder)
    assert caught.value.errno == errno.ELOOP
    assert _fds() == before


def test_a_dangling_final_link_is_refused_as_a_link(folder):
    link = folder / "workspace" / "gone.json"
    link.symlink_to(folder / "nowhere.json")
    with pytest.raises(OSError) as caught:
        open_regular(link, within=folder)
    assert caught.value.errno == errno.ELOOP


def test_a_linked_parent_leaving_within_is_refused(folder, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kg.json").write_bytes(b"from elsewhere\n")
    (folder / "linked").symlink_to(outside, target_is_directory=True)
    before = _fds()
    with pytest.raises(ReadOutside) as caught:
        open_regular(folder / "linked" / "kg.json", within=folder)
    assert caught.value.opened == outside.resolve() / "kg.json"
    assert _fds() == before


def test_a_linked_parent_staying_within_is_read(folder):
    """Its bytes are inside the folder, and every caller compares them with a digest."""
    (folder / "alias").symlink_to(folder / "workspace", target_is_directory=True)
    assert _opened(folder / "alias" / "kg.json", within=folder) == b"the graph\n"


def test_a_fifo_is_refused_at_once(folder):
    fifo = folder / "workspace" / "fifo.json"
    os.mkfifo(fifo)
    before = _fds()
    with pytest.raises(NotRegularFile) as caught:
        _within_two_seconds(lambda: open_regular(fifo, within=folder))
    assert caught.value.path == fifo
    assert _fds() == before


def test_a_socket_is_refused(folder):
    held = socket.socket(socket.AF_UNIX)
    here = os.getcwd()
    os.chdir(folder / "workspace")
    try:
        held.bind("socket.json")
    finally:
        os.chdir(here)
    try:
        with pytest.raises(NotRegularFile):
            open_regular(folder / "workspace" / "socket.json", within=folder)
    finally:
        held.close()


@pytest.mark.parametrize("path", ["/dev/null", "directory"])
def test_a_device_and_a_directory_are_refused(folder, path):
    target = folder / "workspace" if path == "directory" else Path(path)
    before = _fds()
    with pytest.raises(NotRegularFile):
        open_regular(target)
    assert _fds() == before


def test_not_a_regular_file_is_an_os_error_without_a_number():
    """So a caller that words a drive's errors by their number (``ENOSPC``, ``EIO``)
    never takes this for one."""
    refusal = NotRegularFile("/dev/null")
    assert isinstance(refusal, OSError) and refusal.errno is None
    assert refusal.path == Path("/dev/null")
    assert str(refusal) == "/dev/null is not a regular file"


def test_a_hard_link_is_opened(folder, tmp_path):
    os.link(folder / "workspace" / "kg.json", folder / "workspace" / "alias.json")
    assert _opened(folder / "workspace" / "alias.json", within=folder) == b"the graph\n"


def test_follow_links_keeps_the_import_folders_inside_links(folder, tmp_path):
    """The import folder is the operator's: a link there that stays inside it is read
    (``follow_links=True``), and one that leaves it is still refused."""
    inside = folder / "workspace" / "inside.json"
    inside.symlink_to(folder / "workspace" / "kg.json")
    assert _opened(inside, within=folder, follow_links=True) == b"the graph\n"

    (tmp_path / "secret.json").write_bytes(b"not here\n")
    leaving = folder / "workspace" / "leaving.json"
    leaving.symlink_to(tmp_path / "secret.json")
    with pytest.raises(ReadOutside):
        open_regular(leaving, within=folder, follow_links=True)


def test_without_within_nothing_bounds_the_place(folder, tmp_path):
    (tmp_path / "elsewhere.json").write_bytes(b"elsewhere\n")
    assert _opened(tmp_path / "elsewhere.json") == b"elsewhere\n"


def test_a_missing_file_is_the_error_it_is(folder):
    with pytest.raises(FileNotFoundError):
        open_regular(folder / "workspace" / "gone.json", within=folder)
