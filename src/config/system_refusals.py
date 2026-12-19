"""
The system's refusals, by class
===============================
**One classifier for an `OSError` the system raised where a file was opened or
read**, so a message says the cause's class in our words with its next step,
never the exception's text, which can name a path, a limit or a device (the
WebUI skill's §9b); the caller writes the exception to the service log where it
is caught. BACKLOG 117's review (S7-R2, 2026-12-18) began it for a start whose
process, or whose GPU lock's check, the system refused
(`src.api.services.training_manager.start_failure_words`, `src.utils.gpu_lock.
lock_state`); BACKLOG 120 (2026-12-19) moved it here, below `src.utils`, so the
saved settings file's read (`src.config.deployment_settings`) says the same
classes, and added the permission class that read keeps apart.

| Class | Errnos | Next step (for the administrator) |
|---|---|---|
| `OPEN_FILES` | ``EMFILE`` (this process), ``ENFILE`` (the system) | the open-file limit |
| `PERMISSION` | ``EACCES``, ``EPERM`` | the file's permissions |
| `OTHER_CAUSE` | any other (``EIO``, …) | the service log |

A caller that says two classes only (a start's process, the GPU lock's own
check) reads ``errno in TOO_MANY_OPEN_FILES`` and says the rest as another
cause.

Standard library only.

Module: src/config/system_refusals.py
"""
from __future__ import annotations

import errno

#: The system's refusals that say the server has too many files open: the
#: process's own (EMFILE) or the whole system's (ENFILE).
TOO_MANY_OPEN_FILES = frozenset({errno.EMFILE, errno.ENFILE})
#: The system's refusals that say this account may not open the file.
PERMISSION_DENIED = frozenset({errno.EACCES, errno.EPERM})

#: The classes, as a caller tells them apart (never by the words).
OPEN_FILES = "too_many_open_files"
PERMISSION = "permission"
OTHER_CAUSE = "other"


def cause_class(exc: OSError) -> str:
    """`exc`'s class: `OPEN_FILES`, `PERMISSION` or `OTHER_CAUSE`."""
    if exc.errno in TOO_MANY_OPEN_FILES:
        return OPEN_FILES
    if exc.errno in PERMISSION_DENIED:
        return PERMISSION
    return OTHER_CAUSE


__all__ = [
    "OPEN_FILES",
    "OTHER_CAUSE",
    "PERMISSION",
    "PERMISSION_DENIED",
    "TOO_MANY_OPEN_FILES",
    "cause_class",
]
