"""A build whose own read of one input file the system refuses, once.

*2026-12-21, K01 part 2, fix round 2* (BACKLOG 123; the second probe's P1-1 and the cross-layer step's XL-4). The
build reads each input where `src.kg.workspace_build._read_input` says: an ontology where the loader opens it
(`src.ontology.loader`'s ``open``) and duplicates its descriptor for pronto (``os.dup``, which the open-file limit
refuses), after the identity scan has read it; an annotation file where the parser reads it once
(`src.data_sources.hpo_annotations.read_once`). `refuse_build_read` makes the first such read of one role's file
raise the system's `OSError` with `MARKER` for its text and the file's path, as a permission change, an I/O error or
the open-file limit would; every other read is the real one. As a script it runs the build command that way, as the
child a job runner starts (``BUILD_TEST_REFUSE`` in its environment, a JSON object with ``role`` and ``errno``, and
``every`` for `refuse_every_read`; none: the build as it is)::

    python refused_build_reads.py [build_knowledge_graph.py's arguments ...]

Module: tests/fixtures/refused_build_reads.py
"""
from __future__ import annotations

import builtins
import errno
import json
import os
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "build_knowledge_graph.py"
#: The system's text the refusal carries, which no word a reader sees may hold.
MARKER = "REFUSED_READ_SYSTEM_TEXT"
#: Each role's file as the store keeps it.
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}


def refuse_build_read(role: str, number: int) -> Callable[[], None]:
    """Make the build's first read of `role`'s file raise ``OSError(number, MARKER, <path>)``; returns the undo.
    An ontology's open is refused, or with ``EMFILE`` the duplicate of its descriptor (where the limit is met);
    an annotation file's one read."""
    from src.data_sources import hpo_annotations
    from src.ontology import loader

    name = FILES[role]
    state = {"refused": False}

    def ours(path: object) -> bool:
        try:
            return Path(os.fsdecode(path)).name == name and not state["refused"]
        except TypeError:
            return False

    def refuse(path: object) -> None:
        state["refused"] = True
        raise OSError(number, MARKER, str(path))

    if role in ("mondo", "hpo"):
        real_dup, opened = os.dup, set()

        def loader_open(file, *args, **kwargs):
            if ours(file) and number != errno.EMFILE:
                refuse(file)
            handle = builtins.open(file, *args, **kwargs)
            if ours(file):
                opened.add(handle.fileno())
            return handle

        def dup(fd: int) -> int:
            if fd in opened and not state["refused"]:
                refuse(name)
            return real_dup(fd)

        loader.open = loader_open
        os.dup = dup

        def undo() -> None:
            vars(loader).pop("open", None)
            os.dup = real_dup
        return undo

    real_read = hpo_annotations.read_once

    def read_once(path, *args, **kwargs):
        if ours(path):
            refuse(path)
        return real_read(path, *args, **kwargs)

    hpo_annotations.read_once = read_once

    def undo_read() -> None:
        hpo_annotations.read_once = real_read
    return undo_read



def refuse_every_read(role: str, number: int) -> Callable[[], None]:
    """**A refusal that holds** (K01 part 2, fix round 3, the third probe's A; BACKLOG 123, 2026-12-21): every
    open of `role`'s file the build makes raises ``OSError(number, MARKER, <path>)``, as a permission change made
    before the build does (``chmod 000`` under an account without the DAC capabilities): an ontology's from its
    identity scan on (`src.ontology.resolver`'s ``open``, then the loader's), an annotation file's one read. Its
    check (``stat``) is the real one, as such a file's is. Returns the undo."""
    from src.data_sources import hpo_annotations
    from src.ontology import loader, resolver

    name = FILES[role]

    def ours(path: object) -> bool:
        try:
            return Path(os.fsdecode(path)).name == name
        except TypeError:
            return False

    if role in ("mondo", "hpo"):
        def refusing_open(file, *args, **kwargs):
            if ours(file):
                raise OSError(number, MARKER, os.fsdecode(file))
            return builtins.open(file, *args, **kwargs)

        resolver.open = loader.open = refusing_open

        def undo() -> None:
            vars(resolver).pop("open", None)
            vars(loader).pop("open", None)
        return undo

    real_read = hpo_annotations.read_once

    def read_once(path, *args, **kwargs):
        if ours(path):
            raise OSError(number, MARKER, os.fsdecode(path))
        return real_read(path, *args, **kwargs)

    hpo_annotations.read_once = read_once

    def undo_read() -> None:
        hpo_annotations.read_once = real_read
    return undo_read


def main() -> None:
    sys.path.insert(0, str(REPO))
    spec = json.loads(os.environ.get("BUILD_TEST_REFUSE") or "null")
    if spec:
        refuse = refuse_every_read if spec.get("every") else refuse_build_read
        refuse(spec["role"], int(spec["errno"]))
    sys.argv = [str(SCRIPT), *sys.argv[1:]]
    runpy.run_path(str(SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
