"""
A command line printed for an operator to paste
===============================================
Codex's review of 4b0e5b83, B5 (2026-12-15): `scripts/build_knowledge_graph.py`
printed its next steps with each path as it is, so a workspace whose path has a
space split into two arguments when pasted. A word of a printed command is
quoted here, for the shell of the platform the command is printed on:

- POSIX (Linux, macOS): `shlex.quote`, single quotes where a word needs any;
- Windows: the C runtime's rules (`subprocess.list2cmdline`), double quotes
  around a word with a space or a tab, which cmd and PowerShell both pass on
  as one argument for an ordinary path.

A word that needs no quoting is printed as it is on both.

Module: src/utils/command_text.py
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

__all__ = ["shell_command", "shell_word"]


def _windows(windows: bool | None) -> bool:
    return sys.platform == "win32" if windows is None else windows


def shell_word(word: Any, *, windows: bool | None = None) -> str:
    """`word` (a path, say) quoted as one argument of a command printed for this
    platform's shell (`windows` None), or for Windows' or a POSIX shell's."""
    text = str(word)
    return subprocess.list2cmdline([text]) if _windows(windows) else shlex.quote(text)


def shell_command(words: Iterable[Any], *, windows: bool | None = None) -> str:
    """`words` as one command line, each word quoted by `shell_word`."""
    return " ".join(shell_word(word, windows=windows) for word in words)
