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

**The words, by class and by what the system refused** (N3, BACKLOG 122,
2026-12-20; Codex's R9 review of that day): `words` gives the class in a
problem's parentheses for the operation refused (a read, a write, a lock's
open, a folder made, a listing, a rename, a check, a link resolved): "the
server has too many open files", "permission to <verb> it is denied" or "the
system could not <verb> it"; `NEXT_STEP` gives the class's next step for the
administrator, and `refused_words` both for an exception; `said_together` joins
several refusals with each next step said once (N3 fix round 3), and `facts_of` gives
such words' facts without the steps a caller holds as a field (N3 fix round 7). The caller says the
stage that failed in its own subject ("The dataset's split_manifest.json
cannot be read now (…)", "A package export could not be recorded (…)"), so a
manifest read, a record write, a receipt read, a lock open and a module load
are told apart by their subject, never by a second classifier. The saved
settings file's words (`deployment_settings.REFUSED_READ_WORDS`) are this
table's for a read.

Standard library only.

Module: src/config/system_refusals.py
"""
from __future__ import annotations

import errno
from collections.abc import Iterable, Sequence

#: The system's refusals that say the server has too many files open: the
#: process's own (EMFILE) or the whole system's (ENFILE).
TOO_MANY_OPEN_FILES = frozenset({errno.EMFILE, errno.ENFILE})
#: The system's refusals that say this account may not open the file.
PERMISSION_DENIED = frozenset({errno.EACCES, errno.EPERM})

#: The classes, as a caller tells them apart (never by the words).
OPEN_FILES = "too_many_open_files"
PERMISSION = "permission"
OTHER_CAUSE = "other"
CLASSES = (OPEN_FILES, PERMISSION, OTHER_CAUSE)

#: What the system refused: the verb in a class's words (`words`).
READ, WRITE, OPEN, CREATE, LIST, RENAME, CHECK, RESOLVE = (
    "read", "write", "open", "create", "list", "rename", "check", "resolve")

#: **The log record attribute that marks a refusal said by its class** (``logger.warning(...,
#: exc_info=exc, extra={SAID: True})``): a job script's logging draws that record's traceback
#: after `src.utils.logger.SAID_MARK`, which the runner's tail keeps out, since the job's own words
#: say the refusal (K01 part 2, fix round 2, P1-1). *Fix round 4 (the fourth probe's I; BACKLOG
#: 123, 2026-12-21): defined here, below every layer that logs such a refusal (`src.config`'s
#: folder checks among them), and re-exported by `src.utils.logger`, where it was defined.*
SAID = "said_by_class"

#: Each class's next step, which a refusal says after its words: for the
#: administrator, never a setting the reader could change, which cannot
#: correct it.
NEXT_STEP: dict[str, str] = {
    OPEN_FILES: "Ask the administrator to check the open-file limit, then try again.",
    PERMISSION: "Ask the administrator to check the file's permissions, then try again.",
    OTHER_CAUSE: "Ask the administrator to check the service log for the cause, then try again.",
}


def cause_class(exc: OSError) -> str:
    """`exc`'s class: `OPEN_FILES`, `PERMISSION` or `OTHER_CAUSE`."""
    if exc.errno in TOO_MANY_OPEN_FILES:
        return OPEN_FILES
    if exc.errno in PERMISSION_DENIED:
        return PERMISSION
    return OTHER_CAUSE


def words(refused: str, verb: str = READ) -> str:
    """The class `refused` in a problem's parentheses, for a `verb` the system
    refused (`READ`, `WRITE`, …): "the server has too many open files",
    "permission to <verb> it is denied", "the system could not <verb> it"."""
    if refused == OPEN_FILES:
        return "the server has too many open files"
    if refused == PERMISSION:
        return f"permission to {verb} it is denied"
    return f"the system could not {verb} it"


def next_step(refused: str) -> str:
    """The class `refused`'s next step for the administrator (`NEXT_STEP`)."""
    return NEXT_STEP.get(refused, NEXT_STEP[OTHER_CAUSE])


def refused_words(exc: OSError, verb: str = READ) -> tuple[str, str]:
    """`exc`'s class in our words for a refused `verb`, and its next step."""
    refused = cause_class(exc)
    return words(refused, verb), next_step(refused)


def said_together(parts: Iterable[str]) -> str:
    """**Refusals said in one text** (N3 fix round 3, 2026-12-20): each part as its
    caller says it ("<stage> (<class>); <step>", the source store's words), in order,
    joined by "; ", and each class's next step (`NEXT_STEP`) once, after them all,
    never once a part: an export's source files, several roles refused alike. The
    steps follow the parts after one "; ", as the store's own form has it, each its
    own sentence (N3 fix round 5, P4-2: two steps were joined by "; " after their
    full stops, "…then try again.; Ask the administrator …"). Words this gave for several
    steps (the source store's for one kept file, since N3 fix round 7) are a part no more:
    its caller passes their facts (`facts_of`) and their steps, each a part of its own."""
    steps = set(NEXT_STEP.values())
    said: list[str] = []
    after: list[str] = []
    for part in parts:
        pieces = str(part).split("; ")
        said += ["; ".join(piece for piece in pieces if piece not in steps)]
        after += [piece for piece in pieces if piece in steps and piece not in after]
    return "; ".join([words for words in said if words] + ([" ".join(after)] if after else []))


def facts_of(words: str, steps: Sequence[str]) -> str:
    """**The facts of refusals said with their next steps, without them** (N3 fix round 7,
    P7-1 and P6-4, 2026-12-21): `words` as `said_together` gave them for the facts and
    `steps`, the distinct next steps the caller holds as a field
    (`source_store.StoredSource.steps`, `SourceRefused.steps`), which they end with after one
    "; ", each its own sentence; for a reader that says the steps apart from the facts (a
    Check's step line, a package job's card, the export plan's box with other roles), so a
    step is never said inside the facts, and never found by a split of the words (the last
    "; " piece of two steps is not one step). The words as they are when they do not end
    with those steps."""
    tail = "; " + " ".join(steps)
    return words[:-len(tail)] if steps and words.endswith(tail) else words


__all__ = [
    "CHECK",
    "CLASSES",
    "CREATE",
    "LIST",
    "NEXT_STEP",
    "OPEN",
    "OPEN_FILES",
    "OTHER_CAUSE",
    "PERMISSION",
    "PERMISSION_DENIED",
    "READ",
    "RENAME",
    "RESOLVE",
    "SAID",
    "TOO_MANY_OPEN_FILES",
    "WRITE",
    "cause_class",
    "facts_of",
    "next_step",
    "refused_words",
    "said_together",
    "words",
]
